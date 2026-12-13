% Single source of glossary terms; included by sites/<book>/glossary.md
:::{glossary}  
Absolute value {tags}`math`
: For {term}`commutative rings <Commutative ring>` $R$ and $S$, with $S$ a {term}`partial order`, a function $f : R \to S$ is an absolute value, `IsAbsoluteValue f`, when for all $x, y : R$: $0 \le f\,x$; $f\,x = 0 \leftrightarrow x = 0$ (using {term}`equality <Equality>` and {term}`logical equivalence`); $f\,(x + y) \le f\,x + f\,y$; and $f\,(x \cdot y) = f\,x \cdot f\,y$. Mathlib asks only that $R$ and $S$ be semirings. This is a class of proofs, so it is a proposition.

Accessibility {tags}`math, lean-lang`
: For a relation $r$ on a type $\alpha$, `Acc r` is the inductive family of propositions with one constructor, `Acc.intro x : (∀ y, r y x → Acc r y) → Acc r x`: an element $x$ is accessible when every $y$ with $r\,y\,x$ is. The kernel adds the recursor `Acc.rec`. A relation is well founded, `WellFounded r`, when every element is accessible, and `WellFounded.fix F x` defines a value at $x$ from the values at all $y$ with $r\,y\,x$, by `Acc.rec` on a proof that $x$ is accessible. This notion concerns a relation on a type, unlike a {term}`well-founded <Well-Founded>` structure of definitions.

Adjoining a top element {tags}`math`
: For a type $\alpha$, `WithTop α := Option α` ({term}`option type`), with $\top :=$ `none` and $\uparrow a :=$ `some a`. The order puts $\top$ above every element: $a \le \top$, and $\uparrow a \le \uparrow b \leftrightarrow a \le b$. `untopD d` sends $\top$ to $d$ and $\uparrow a$ to $a$.

Almost everywhere {tags}`math, measure theory`
: For a {term}`measure` $\mu$, `ae μ` is `Filter.ofCountableUnion {s | μ s = 0} _ _`, the {term}`filter <Filter from countable unions>` of the sets whose complement has measure zero. A property holds almost everywhere, `∀ᵐ x ∂μ, p x`, when `∀ᶠ x in ae μ, p x`, and `f =ᵐ[μ] g` means `f =ᶠ[ae μ] g` ({term}`filter`).

Almost everywhere measurable {tags}`math, measure theory`
: A function $f$ is almost everywhere measurable for a {term}`measure` $\mu$, `AEMeasurable f μ`, when some {term}`measurable function` $g$ has `f =ᵐ[μ] g` ({term}`almost everywhere`, {term}`existential quantifier <Existential quantifier>`, {term}`conjunction`).

Almost everywhere strongly measurable {tags}`math, measure theory`
: A function $f$ is almost everywhere strongly measurable for a {term}`measure` $\mu$, `AEStronglyMeasurable f μ`, when some {term}`strongly measurable` $g$ has `f =ᵐ[μ] g` ({term}`almost everywhere`, {term}`existential quantifier <Existential quantifier>`, {term}`conjunction`).

Archimedean {tags}`math`
: For an additive commutative monoid $\alpha$ with a {term}`partial order`, such as a {term}`commutative ring` with one, `Archimedean α` says that for all $x, y : \alpha$ with $0 < y$ there is a {term}`natural number <Natural number>` $n$ with $x \le n \bullet y$ ({term}`existential quantifier <Existential quantifier>`), where $n \bullet y$ is `nsmul n y`, the sum of $n$ copies of $y$. It is a class of proofs, so it is a proposition: every positive element, added to itself often enough, passes every element.

Blended variance {tags}`math, probability theory, kalman filtering`
: For {term}`real numbers <Real number>` $P$, $R$ and $a$, `blendVar P R a := (1 − a) ^ 2 · P + a ^ 2 · R` ({term}`real commutative ring`). It is the variance of the blended estimate $(1 - a) X + a Y$ of two estimates whose independent errors have variances $P$ and $R$, and $a$ is the gain.

Block matrix {tags}`math, linear algebra`
: For {term}`matrices <Matrix>` $A$ : `Matrix n l α`, $B$ : `Matrix n m α`, $C$ : `Matrix o l α` and $D$ : `Matrix o m α`, the block matrix `fromBlocks A B C D` : `Matrix (n ⊕ o) (l ⊕ m) α` is `of ((fun i ↦ A i ⊕ᵥ B i) ⊕ᵥ (fun i ↦ C i ⊕ᵥ D i))`, with rows and columns indexed by {term}`sum types <Sum type>`. Its entry at `(inl i, inl j)` is $A\,i\,j$, at `(inl i, inr j)` it is $B\,i\,j$, at `(inr i, inl j)` it is $C\,i\,j$, and at `(inr i, inr j)` it is $D\,i\,j$, by the computation rule of `Sum.rec`. So it is the matrix $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$.

Bochner integral {tags}`math, measure theory`
: For a {term}`measure` $\mu$ and a function $f$ to a real normed space $G$, `∫ x, f x ∂μ` is `if CompleteSpace G then (if hf : Integrable f μ then L1.integral (hf.toL1 f) else 0) else 0` ({term}`if-then-else <If-then-else>`, {term}`classical decidability <Classical decidability>`, {term}`integrable function`, {term}`integral on L1`, {term}`Lp space`, {term}`completeness of the reals`). A function that is not integrable has integral $0$. For a random variable $X$, `μ[X]` is `∫ ω, X ω ∂μ`, its expectation.

Boolean {tags}`math, lean-lang`
: The type `Bool` is the inductive type with the two constructors `false` and `true`. The kernel adds the recursor `Bool.rec`, with `Bool.rec f t false ≡ f` and `Bool.rec f t true ≡ t`. Unlike a proposition, a Boolean is data: a program can compute it and branch on it.

Boolean and {tags}`math, lean-lang`
: For {term}`Booleans <Boolean>` $a$ and $b$, `a && b` (Lean's `Bool.and`) is defined by recursion on $a$: `false && b := false` and `true && b := b`.

Boolean reflection {tags}`math, lean-lang, logic`
: For a {term}`Boolean` $b$ and a proposition $p$, `Bool.Reflects b p` is defined by recursion on $b$: `Bool.Reflects false p := ¬p` and `Bool.Reflects true p := p`, using {term}`negation <Negation>`. It says that $b$ answers the question whether $p$ holds correctly.

Borel sigma-algebra {tags}`math, measure theory`
: For a type with a topology ({term}`topology and limits`), `borel α` is the {term}`generated sigma-algebra` of its open sets. Mathlib makes it the {term}`measurable space` of the {term}`real numbers <Real number>` (`Real.measurableSpace := borel ℝ`) and of the {term}`extended nonnegative real numbers <Extended nonnegative real number>`.

Cauchy completion {tags}`math, number systems`
: The Cauchy completion of $\mathbb Q$, `CauSeq.Completion.Cauchy abs`, is the {term}`quotient <Quotient>` of the {term}`Cauchy sequence type` by the {term}`Cauchy sequence equivalence`. For a sequence $f$, `mk f` is its class `⟦f⟧`, and for a {term}`rational number` $x$, `ofRat x` is `mk (const x)`, using the {term}`Cauchy sequence operations`.

Cauchy completion inverse {tags}`math, number systems`
: On the {term}`Cauchy completion`, $x^{-1}$ is `Quotient.liftOn x (f ↦ mk (if h : LimZero f then 0 else inv f h))`, using the {term}`quotient <Quotient>`, {term}`if-then-else <If-then-else>`, {term}`limit zero`, the {term}`Cauchy sequence inverse` and the {term}`Cauchy completion operations`. Whether `LimZero f` holds is decided by {term}`classical decidability <Classical decidability>`, so the inverse is `noncomputable`.

Cauchy completion operations {tags}`math, number systems`
: On the {term}`Cauchy completion`, $0 :=$ `ofRat 0` and $1 :=$ `ofRat 1`. Addition, multiplication and subtraction are `Quotient.map₂` of the {term}`Cauchy sequence operations`, and negation, scalar multiplication and powers are `Quotient.map` of the operations on sequences ({term}`quotient lifts and maps`), so that `mk f + mk g ≡ mk (f + g)`, and likewise for the others. Also `natCast n := mk n` and `intCast z := mk z`, the classes of the casts of sequences, for a {term}`natural number <Natural number>` $n$ and an {term}`integer <Integer>` $z$, and `ratCast q := ofRat q` for a {term}`rational number` $q$, with the {term}`rational commutative ring`.

Cauchy sequence {tags}`math, number systems`
: A sequence $f : \mathbb N \to \mathbb Q$ of {term}`rational numbers <Rational number>` is a Cauchy sequence, `IsCauSeq abs f`, when for every $\varepsilon > 0$ there is an index $i$ with $\mathrm{abs}\,(f\,j - f\,i) < \varepsilon$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier>`, with the {term}`natural number order`). Here $\mathrm{abs}$ is the {term}`lattice absolute value`, and the arithmetic and order are those of the {term}`rational field` and the {term}`rational linear order`. Mathlib allows every `abv : β → α` in place of $\mathrm{abs}$, for a field $\alpha$ with a linear order that is a strict ordered ring and a ring $\beta$.

Cauchy sequence equivalence {tags}`math, number systems`
: The instance `CauSeq.equiv` is the {term}`setoid <Setoid>` on the {term}`Cauchy sequence type` with $f \approx g$ when `LimZero (f − g)`: two sequences are equivalent when their difference has {term}`limit zero`, with the difference from the {term}`Cauchy sequence operations`.

Cauchy sequence inverse {tags}`math, number systems`
: For an element $f$ of the {term}`Cauchy sequence type` and a proof $h_f$ of $\lnot$`LimZero f` ({term}`negation <Negation>` of {term}`limit zero`), `CauSeq.inv f h_f` is the sequence $n \mapsto (f\,n)^{-1}$, with the inverse from the {term}`rational field`.

Cauchy sequence lattice operations {tags}`math, number systems`
: On the {term}`Cauchy sequence type`, $(f \sqcup g)\,n := f\,n \sqcup g\,n$ and $(f \sqcap g)\,n := f\,n \sqcap g\,n$, pointwise, where on {term}`rational numbers <Rational number>` $\sqcup$ and $\sqcap$ are $\max$ and $\min$, from the {term}`lattice of a linear order` for the {term}`rational linear order`.

Cauchy sequence operations {tags}`math, number systems`
: The operations on the {term}`Cauchy sequence type` act pointwise, with the operations of the {term}`rational commutative ring`: $(f + g)\,n := f\,n + g\,n$, $(f \cdot g)\,n := f\,n \cdot g\,n$, $(-f)\,n := -f\,n$, $(f - g)\,n := f\,n - g\,n$, $(f^m)\,n := (f\,n)^m$ for a {term}`natural number <Natural number>` $m$, and $(c \bullet f)\,n := c \bullet f\,n$ for a scalar $c$. For $x : \mathbb Q$, `const x` is the constant sequence with `const x n := x`. Then $0 :=$ `const 0`, $1 :=$ `const 1`, `natCast n := const (natCast n)` for a natural number $n$, and `intCast z := const (intCast z)` for an {term}`integer <Integer>` $z$. Each operation is defined together with a proof that its result is a {term}`Cauchy sequence`.

Cauchy sequence order {tags}`math, number systems`
: An element $f$ of the {term}`Cauchy sequence type` is positive, `Pos f`, when there are $K > 0$ and an index $i$ with $K \le f\,j$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier>`, with the {term}`natural number order` and the {term}`rational linear order`): the sequence is eventually bounded away from zero from above. Then $f < g$ is `Pos (g − f)`, with the difference from the {term}`Cauchy sequence operations`, and $f \le g$ is the {term}`disjunction` $f < g \lor f \approx g$, with the {term}`Cauchy sequence equivalence`.

Cauchy sequence type {tags}`math, number systems`
: `CauSeq ℚ abs` is the {term}`subtype <Subtype>` `{f : ℕ → ℚ // IsCauSeq abs f}` of the {term}`Cauchy sequences <Cauchy sequence>` of {term}`rational numbers <Rational number>`. We write $f\,n$ for the value at $n$ of the underlying function of an element $f$.

Classical choose {tags}`math, lean-lang, logic`
: For a predicate $p$ on a type $\alpha$ and a proof $h$ of the {term}`existential quantifier <Existential quantifier>` $\exists x, p\,x$, `Classical.indefiniteDescription p h` is the element `Classical.choice _` of the {term}`subtype <Subtype>` `{x // p x}`, which the axiom of choice picks given a proof `_` that the subtype is a {term}`nonempty type <Nonempty type>`. `Classical.choose h` is its `val` field. Its property `Classical.choose_spec h : p (Classical.choose h)` is the `property` field of the same element.

Classical decidability {tags}`math, lean-lang, logic`
: For every proposition $p$, `Classical.propDecidable p : Decidable p` is `Classical.choice _`, where the proof `_` that `Decidable p` is a {term}`nonempty type <Nonempty type>` is built by cases on the law of excluded middle, $p \lor \lnot p$: from a proof $h$ of $p$ it is `⟨isTrue h⟩`, and from a proof $h$ of $\lnot p$ it is `⟨isFalse h⟩` ({term}`decisions from proofs <Decision from a proof>`). The command `open scoped Classical` makes it an instance, so that every proposition counts as a {term}`decidable proposition <Decidable proposition>` and {term}`if-then-else <If-then-else>` can branch on it. No program computes it, so Lean marks definitions that use it `noncomputable`.

Commutative ring {tags}`math`
: For a type $\alpha$, an instance of the class `CommRing α` provides $0, 1 : \alpha$, the operations $+$, $\cdot$, $-a$ and $a - b$, scalar multiples `nsmul : ℕ → α → α` and `zsmul : ℤ → α → α`, powers `npow : ℕ → α → α`, and casts `natCast : ℕ → α` and `intCast : ℤ → α` from the {term}`natural numbers <Natural number>` and the {term}`integers <Integer>`. Its laws, stated with {term}`equality <Equality>`, are: $+$ is associative and commutative, $0 + a = a + 0 = a$, $-a + a = 0$, and $a - b = a + -b$; $\cdot$ is associative and commutative, $1 \cdot a = a \cdot 1 = a$, $0 \cdot a = a \cdot 0 = 0$, and $\cdot$ distributes over $+$; `nsmul 0 a = 0` and `nsmul (succ n) a = nsmul n a + a`; `zsmul 0 a = 0`, `zsmul (ofNat (succ n)) a = zsmul (ofNat n) a + a`, and `zsmul (negSucc n) a = −zsmul (ofNat (succ n)) a`; `npow 0 a = 1` and `npow (succ n) a = npow n a · a`; `natCast 0 = 0` and `natCast (succ n) = natCast n + 1`; and `intCast (ofNat n) = natCast n` and `intCast (negSucc n) = −natCast (succ n)`.

Comparison by less and equal {tags}`math, lean-lang`
: For a type with $<$ and $=$ both {term}`decidable <Decidable proposition>`, `compareOfLessAndEq x y` is the {term}`ordering <Ordering>` `if x < y then lt else if x = y then eq else gt`, using {term}`if-then-else <If-then-else>`.

Complete lattice {tags}`math`
: For a type $\alpha$, an instance of `CompleteLattice α` is a {term}`lattice` with a greatest element $\top$, a least element $\bot$, and functions `sSup, sInf : Set α → α` such that `sSup s` is a least upper bound and `sInf s` a greatest lower bound of every {term}`set <Set>` $s$ ({term}`upper and lower bounds`). A `CompleteLinearOrder` is a complete lattice that is a {term}`linear order`. The supremum of a family is `⨆ i, f i := sSup (Set.range f)` ({term}`set operations`).

Completeness of the reals {tags}`math, number systems`
: Mathlib's instance `CompleteSpace ℝ` says that every Cauchy {term}`filter` for the metric $\mathrm{dist}\,x\,y := |x - y|$ on the {term}`real numbers <Real number>` converges ({term}`topology and limits`). Mathlib proves it with the limits of Cauchy sequences of real numbers, `CauSeq.lim`. It is not expanded on this site.

Conditionally complete linear order {tags}`math`
: For a type $\alpha$, an instance of the class `ConditionallyCompleteLinearOrder α` is a {term}`lattice` with functions `sSup, sInf : Set α → α` on {term}`sets <Set>` and these laws, stated with {term}`upper and lower bounds`: `s.Nonempty → BddAbove s → IsLUB s (sSup s)` and `s.Nonempty → BddBelow s → IsGLB s (sInf s)`, where `s.Nonempty` is an {term}`existential quantifier <Existential quantifier>`; $a \le b \lor b \le a$ (a {term}`disjunction`); {term}`decisions <Decidable proposition>` of $a \le b$, $a = b$ and $a < b$; `¬BddAbove s → sSup s = sSup ∅` and `¬BddBelow s → sInf s = sInf ∅` (with {term}`negation <Negation>` and {term}`equality <Equality>`); and `compare a b := compareOfLessAndEq a b` ({term}`comparison by less and equal`). So in such an order every nonempty set that is bounded above has a least upper bound, and `sSup s` is one. Mathlib assembles the class from `ConditionallyCompleteLattice`, `SupSet`, `InfSet` and `Ord`.

Conjunction {tags}`math, lean-lang, logic`
: For propositions $a$ and $b$, the conjunction $a \land b$ (Lean's `And a b`) is the structure with the single constructor `And.intro : a → b → a ∧ b`. Its fields `left : a` and `right : b` are the two proofs.

Constant kernel {tags}`math, probability theory`
: For a {term}`measure` $\mu$ on $\beta$, `Kernel.const α μ` is the {term}`kernel` from $\alpha$ to $\beta$ with `toFun _ := μ`, measurable because a constant map is.

Coprime {tags}`math, number systems`
: {term}`Natural numbers <Natural number>` $m$ and $n$ are coprime (Lean's `Nat.Coprime m n`) when their {term}`greatest common divisor` is $\mathrm{succ}\,\mathrm{zero}$, that is, $1$.

Countable set {tags}`math, set theory`
: A {term}`set <Set>` $s$ is countable, `Set.Countable s`, when some function $f$ from its elements to the {term}`natural numbers <Natural number>` is injective: $f\,x = f\,y \to x = y$ ({term}`equality <Equality>`, {term}`existential quantifier <Existential quantifier>`, {term}`subtype`). Mathlib states it as `Countable ↥s`.

Covariance {tags}`math, probability theory, kalman filtering`
: For real random variables $X$ and $Y$ and a {term}`measure` $\mu$, `covariance X Y μ := ∫ ω, (X ω − μ[X]) · (Y ω − μ[Y]) ∂μ`, written `cov[X, Y; μ]` ({term}`Bochner integral`, {term}`real commutative ring`).

Decidable proposition {tags}`math, lean-lang, logic`
: For a proposition $p$, the class `Decidable p` is the structure with the fields `decide : Bool` and `reflects_decide : Bool.Reflects decide p`: a {term}`Boolean` together with a proof of the {term}`Boolean reflection` that says it answers $p$ correctly. An instance of `Decidable p` decides $p$, and $p$ is then called decidable.

Decision from a proof {tags}`math, lean-lang, logic`
: For a proposition $p$, `isTrue (h : p) : Decidable p` is `⟨true, h⟩`, and `isFalse (h : ¬p) : Decidable p` is `⟨false, h⟩`: a proof of $p$, or of its {term}`negation <Negation>`, decides $p$. The proofs fit because `Bool.Reflects true p` is $p$ and `Bool.Reflects false p` is $\lnot p$, by the definition of {term}`Boolean reflection`.

Definition {tags}`math, kinesiology, logic`
: (Of a term) a set of requirements which are necessary and sufficient to be in the category labeled by the term.  

Dirac measure {tags}`math, measure theory`
: For an element $a$ of a {term}`measurable space`, `Measure.dirac a` is `(OuterMeasure.dirac a).toMeasure _` ({term}`measure from an outer measure`), where the {term}`outer measure` `OuterMeasure.dirac a` gives a {term}`set <Set>` $s$ the value `if a ∈ s then 1 else 0` ({term}`if-then-else <If-then-else>`, {term}`classical decidability <Classical decidability>`, {term}`extended nonnegative real arithmetic`).

Disjunction {tags}`math, lean-lang, logic`
: For propositions $a$ and $b$, the disjunction $a \lor b$ (Lean's `Or a b`) is the inductive type with the constructors `Or.inl : a → a ∨ b` and `Or.inr : b → a ∨ b`. Its recursor is proof by cases: for every proposition $c$, if $a \to c$ and $b \to c$, then $a \lor b \to c$.

Dot product {tags}`math, linear algebra`
: For a {term}`finite type` $m$ and vectors $v, w : m \to \alpha$ over a {term}`commutative ring` $\alpha$ ({term}`matrix <Matrix>`), the dot product is $v \dotv w := \sum_i v\,i \cdot w\,i$ ({term}`sum over a finite set`). Mathlib asks only that $\alpha$ have a multiplication and be an additive commutative monoid.

Equality {tags}`math, lean-lang, logic`
: For a type $\alpha$ and $a, b : \alpha$, the proposition $a = b$ (Lean's `Eq a b`) is the inductive type with the single constructor `Eq.refl a : a = a`. The kernel adds the recursor `Eq.rec`: for every type $C\,x\,h$ given for each $x : \alpha$ and each proof $h$ of $a = x$, it turns an element $c$ of $C\,a\,(\texttt{Eq.refl}\ a)$ and a proof $h$ of $a = b$ into an element of $C\,b\,h$, with the computation rule `Eq.rec c (Eq.refl a) ≡ c`. When $C$ does not depend on the proof, this is `Eq.ndrec`, which turns an element of $C\,a$ and a proof of $a = b$ into an element of $C\,b$.

Existential quantifier {tags}`math, lean-lang, logic`
: For a predicate $p : \alpha \to \mathrm{Prop}$, the proposition $\exists x, p\,x$ (Lean's `Exists p`) is the inductive type with the single constructor `Exists.intro (w : α) : p w → ∃ x, p x`. Its recursor proves a proposition $c$ from $\exists x, p\,x$, given a proof of $c$ from every $w$ with $p\,w$. Because $\exists x, p\,x$ is a proposition, its recursor only produces proofs: it never hands out the witness $w$ as data.

Extended nonnegative real arithmetic {tags}`math, number systems`
: Mathlib's instances on the {term}`extended nonnegative real numbers <Extended nonnegative real number>` come from those of `WithTop ℝ≥0`: a {term}`complete lattice` that is a {term}`linear order`, and a commutative semiring (a {term}`commutative ring <Commutative ring>` without negation) with $a + \infty = \infty$, $0 \cdot \infty = 0$ and $a \cdot \infty = \infty$ for $a \neq 0$. The proofs of their laws are not expanded on this site.

Extended nonnegative real number {tags}`math, number systems`
: The type `ENNReal`, written $\mathbb R_{\ge 0}^{\infty}$ or `ℝ≥0∞`, is `WithTop ℝ≥0` ({term}`adjoining a top element` to the {term}`nonnegative real numbers <Nonnegative real number>`), with $\infty := \top$. `ENNReal.toNNReal := untopD 0` sends $\infty$ to $0$, `ENNReal.toReal a` is the {term}`real number` of `a.toNNReal`, and `ENNReal.ofReal r` is $\uparrow$`(Real.toNNReal r)`. Measures and the Lebesgue integral take their values here.

Extended variance {tags}`math, probability theory`
: For a real random variable $X$ and a {term}`measure` $\mu$, `evariance X μ := ∫⁻ ω, ‖X ω − μ[X]‖ₑ ^ 2 ∂μ`, written `eVar[X; μ]`: the {term}`Lebesgue integral` of the squared distance to the mean ({term}`Bochner integral`, {term}`real norms`, {term}`extended nonnegative real arithmetic`, {term}`real commutative ring`). It is $\infty$ when the second moment is infinite.

False {tags}`math, lean-lang, logic`
: The proposition `False` is the inductive type with no constructors, so it has no proof. The kernel adds the recursor `False.rec`, which turns a proof $h$ of `False` into an element of $C\,h$, for every type $C\,h$ given for each proof $h$ of `False`. When $C$ does not depend on the proof, this is `False.elim : False → C`: a proof of `False` gives an element of every type.

Field {tags}`math`
: For a type $K$, an instance of the class `Field K` is a {term}`commutative ring` together with an inverse $a^{-1}$, a division $a / b$, integer powers `zpow : ℤ → K → K`, casts `ratCast : ℚ → K` and `nnratCast : ℚ≥0 → K` from the {term}`rational numbers <Rational number>` and the {term}`nonnegative rationals <Nonnegative rational>`, and scalar multiples `qsmul : ℚ → K → K` and `nnqsmul : ℚ≥0 → K → K`. Its laws are: $a / b = a \cdot b^{-1}$; $a \ne 0 \to a \cdot a^{-1} = 1$ (using {term}`negation <Negation>` and {term}`equality <Equality>`); $0^{-1} = 0$; $\exists\,a\,b, a \ne b$ (an {term}`existential quantifier <Existential quantifier>`); `zpow (ofNat zero) a = 1`, `zpow (ofNat (succ n)) a = zpow (ofNat n) a · a`, and `zpow (negSucc n) a = (zpow (ofNat (succ n)) a)⁻¹`; `ratCast q = intCast q.num / natCast q.den`; `nnratCast q = natCast (natAbs q.val.num) / natCast q.val.den`, with the {term}`absolute value <Integer absolute value>`; and `qsmul q a = ratCast q · a` and `nnqsmul q a = nnratCast q · a`. In Mathlib a field is a commutative ring that is a division ring, and the class is assembled from `DivInvMonoid`, `Nontrivial`, `NNRatCast` and `RatCast`.

Filter {tags}`math`
: For a type $\alpha$, a filter $l$ is a structure with a field `sets`, a {term}`set <Set>` of sets of elements of $\alpha$, that contains `univ`, contains every superset of each of its sets, and contains the intersection of every two of its sets ({term}`set operations`). For a property $p$, `∀ᶠ x in l, p x` means that `{x | p x}` is in $l$, and `f =ᶠ[l] g` means `∀ᶠ x in l, f x = g x` ({term}`equality <Equality>`). The filter `pure a` consists of the sets containing $a$. A filter describes which sets are large: a property holds eventually along $l$ when it holds on a set of $l$.

Filter from countable unions {tags}`math, measure theory`
: For a family $l$ of {term}`sets <Set>` that contains the union of every {term}`countable <Countable set>` subfamily and every subset of each of its members, `Filter.ofCountableUnion l _ _` is the {term}`filter` of the sets whose complement is in $l$ ({term}`set operations`).

Finite integral {tags}`math, measure theory`
: A function $f$ has a finite integral for a {term}`measure` $\mu$, `HasFiniteIntegral f μ`, when `∫⁻ a, ‖f a‖ₑ ∂μ < ∞` ({term}`Lebesgue integral`, {term}`real norms`, {term}`extended nonnegative real arithmetic`).

Finite measure {tags}`math, measure theory`
: A {term}`measure` $\mu$ is finite, `IsFiniteMeasure μ`, when $\mu$ `univ` $< \infty$ ({term}`set operations`, {term}`extended nonnegative real arithmetic`). It is a class of proofs, so it is a proposition.

Finite set {tags}`math, linear algebra`
: For a type $\alpha$, `Finset α` is the structure with the fields `val : Multiset α` and `nodup : Nodup val` ({term}`multiset <Multiset>`, {term}`multiset operations`): a multiset without duplicates. For $s$ : `Finset α`, $a \in s$ is $a \in s.\mathrm{val}$.

Finite sum {tags}`math`
: Mathlib's `Finset α` is the type of finite sets of elements of $\alpha$: lists without duplicates, up to order, a {term}`quotient <Quotient>`. For a finite set $s$ and a function $f$ to an additive commutative monoid, `∑ x ∈ s, f x` is the sum of the values. `Set.Finite s` says that a {term}`set <Set>` has finitely many elements. The Linear Algebra chapter defines finite sets and their sums in full, as {term}`finite set` and {term}`sum over a finite set`; `Set.Finite` is not expanded on this site.

Finite type {tags}`math, linear algebra`
: For a type $\alpha$, an instance of the class `Fintype α` provides a {term}`finite set` `elems : Finset α` and a proof `complete : ∀ x, x ∈ elems`: every element of $\alpha$ is in it. `Finset.univ := Fintype.elems` is the finite set of all elements of $\alpha$.

Floor ring {tags}`math`
: For a ring $\alpha$ with a {term}`linear order` (a {term}`commutative ring` in this chapter), an instance of `FloorRing α` gives functions `floor, ceil : α → ℤ` with $z \le \mathrm{floor}\,a \leftrightarrow \mathtt{intCast}\,z \le a$ and $\mathrm{ceil}\,a \le z \leftrightarrow a \le \mathtt{intCast}\,z$ for every {term}`integer <Integer>` $z$ ({term}`logical equivalence`, {term}`integer order`). Mathlib writes $\lfloor a\rfloor$ for `Int.floor a := floor a` and $\lceil a\rceil$ for `Int.ceil a := ceil a`. The instance `FloorRing.toFloorSemiring` adds the natural ceiling `Nat.ceil`, written $\lceil a\rceil_+$ and defined as `toNat ⌈a⌉` ({term}`integer to natural number`).

Generated sigma-algebra {tags}`math, measure theory`
: For a family $s$ of {term}`sets <Set>`, `MeasurableSpace.generateFrom s` is the {term}`measurable space` whose measurable sets are those of `GenerateMeasurable s`, the inductive predicate with four constructors: every $u \in s$, the empty set, the complement of a set of the predicate, and the union of a sequence of them ({term}`set operations`). It is the least σ-algebra containing $s$.

Greatest common divisor {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, `Nat.gcd m n`, written $\gcd\,m\,n$, is `if m = zero then n else gcd (n % m) m`, using {term}`if-then-else <If-then-else>` and the {term}`remainder <Natural number remainder>`. It is defined by structural recursion on a bound for $m$ (Lean's `WellFounded.Nat.fix`), as the remainder is.

Greatest integer with a property {tags}`math, number systems`
: For a predicate $P$ on the {term}`integers <Integer>` that is a {term}`decidable proposition` at each integer, an integer $b$ with $P\,z \to z \le b$ for every $z$ ({term}`integer order`), and a proof that $P$ holds at some integer ({term}`existential quantifier <Existential quantifier>`), `Int.greatestOfBdd b Hb Hinh` is an element of the {term}`subtype <Subtype>` `{m : ℤ // P m ∧ ∀ z, P z → z ≤ m}` ({term}`conjunction`): the greatest integer at which $P$ holds, together with the proofs. It is defined as $-m$ ({term}`integer negation`), where $m$ is `Int.leastOfBdd (−b) _ _` for the predicate $z \mapsto P\,(-z)$, and `Int.leastOfBdd b Hb Hinh := b + ofNat (Nat.find h)` ({term}`integer addition`) for the {term}`least natural number with a property` $n$ with $P\,(b + \mathtt{ofNat}\,n)$. The proofs inside use the {term}`integer linear order`.

Hermitian matrix {tags}`math, linear algebra`
: A square {term}`matrix <Matrix>` $M$ is Hermitian, `M.IsHermitian`, when $M^{\mathsf H} = M$ ({term}`equality <Equality>`). The conjugate transpose $M^{\mathsf H}$ is the {term}`transpose <Matrix transpose>` with `star` applied to each entry. On the {term}`real numbers <Real number>`, Mathlib's instance `instStarRingReal := starRingOfComm` makes `star` the identity, so $M^{\mathsf H} = M^\top$, and a real Hermitian matrix is a symmetric one: $M^\top = M$.

Identity matrix {tags}`math, linear algebra`
: For a type $n$ with {term}`decidable equality <Decidable proposition>` and $d : n \to \alpha$, the diagonal matrix is `diagonal d := of (fun i j ↦ if i = j then d i else 0)` ({term}`matrix <Matrix>`, {term}`if-then-else <If-then-else>`). The identity matrix is `1 := diagonal (fun _ ↦ 1)`: it has $1$ on the diagonal and $0$ elsewhere.

If-then-else {tags}`math, lean-lang`
: For a {term}`decidable proposition <Decidable proposition>` $c$ and functions $t : c \to \alpha$ and $e : \lnot c \to \alpha$, `dite c t e`, written `if h : c then t h else e h`, is defined by `Bool.rec` on `decide c`, applied to `reflects_decide`. When `decide c` is `true`, `reflects_decide` is a proof of $c$, by the definition of {term}`Boolean reflection`, and it is passed to $t$. When `decide c` is `false`, it is a proof of $\lnot c$, and it is passed to $e$. For $a, b : \alpha$, `if c then a else b` is `dite c (fun _ ↦ a) (fun _ ↦ b)`.

Independent families of sets {tags}`math, probability theory`
: For families $s_1$ and $s_2$ of {term}`sets <Set>`, a {term}`kernel` $\kappa$ and a {term}`measure` $\mu$, `Kernel.IndepSets s₁ s₂ κ μ` says that for all $t_1 \in s_1$ and $t_2 \in s_2$, `∀ᵐ a ∂μ, κ a (t₁ ∩ t₂) = κ a t₁ · κ a t₂` ({term}`almost everywhere`, {term}`set operations`, {term}`extended nonnegative real arithmetic`, {term}`equality <Equality>`).

Independent functions {tags}`math, probability theory`
: Two functions $f$ and $g$ on a {term}`measurable space` are independent for a {term}`measure` $\mu$, `IndepFun f g μ`, written `f ⟂ᵢ[μ] g`, when they are {term}`kernel-independent functions` for the {term}`constant kernel` `Kernel.const Unit μ` ({term}`unit type`) and the {term}`Dirac measure` `dirac ()`. Unfolded, $\mu\,(f^{-1}\,s \cap g^{-1}\,t) = \mu\,(f^{-1}\,s) \cdot \mu\,(g^{-1}\,t)$ for all measurable $s$ and $t$.

Independent sigma-algebras {tags}`math, probability theory`
: Two {term}`measurable spaces <Measurable space>` $m_1$ and $m_2$ on the same type are independent for a {term}`kernel` $\kappa$ and a {term}`measure` $\mu$, `Kernel.Indep m₁ m₂ κ μ`, when their measurable sets are {term}`independent families of sets`.

Integer {tags}`math, number systems`
: The type `Int`, written $\mathbb Z$, is the inductive type with the constructors `ofNat : ℕ → ℤ` and `negSucc : ℕ → ℤ`. `ofNat n` is the {term}`natural number <Natural number>` $n$ as an integer, and `negSucc n` stands for $-(n + 1)$. The kernel adds the recursor `Int.rec`, with `Int.rec f g (ofNat n) ≡ f n` and `Int.rec f g (negSucc n) ≡ g n`.

Integer absolute value {tags}`math, number systems`
: For an {term}`integer <Integer>` $a$, the {term}`natural number <Natural number>` `Int.natAbs a` is defined by cases on $a$: `natAbs (ofNat m) := m` and `natAbs (negSucc m) := succ m`.

Integer addition {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a + b$ (Lean's `Int.add`) is defined by cases on both, using {term}`natural number addition` and the {term}`difference of naturals <Integer difference of naturals>`: `ofNat m + ofNat n := ofNat (m + n)`, `ofNat m + negSucc n := subNatNat m (succ n)`, `negSucc m + ofNat n := subNatNat n (succ m)`, and `negSucc m + negSucc n := negSucc (succ (m + n))`.

Integer commutative ring {tags}`math, number systems`
: The instance `Int.instCommRing` of the {term}`commutative ring` class on the {term}`integers <Integer>` takes $0$ and $1$ ({term}`integer zero and one`), $+$ ({term}`integer addition`), $\cdot$ ({term}`integer multiplication`), $-a$ ({term}`integer negation`) and $a - b$ ({term}`integer subtraction`) from `Int`. It sets `nsmul n a := ofNat n · a`, `zsmul m a := m · a`, `npow n a := a ^ n` (the {term}`integer power`), `natCast := ofNat` and `intCast z := z`.

Integer decidable equality {tags}`math, number systems`
: `Int.decEq a b` decides the {term}`equality <Equality>` $a = b$ of {term}`integers <Integer>` by cases: for `ofNat m` and `ofNat n`, and for `negSucc m` and `negSucc n`, it is `isTrue _` or `isFalse _` according to the {term}`natural number decidable equality` `Nat.decEq m n`, and for `ofNat` and `negSucc` in either order it is `isFalse _`. These are {term}`decisions from proofs <Decision from a proof>`, which make $a = b$ a {term}`decidable proposition <Decidable proposition>`.

Integer decidable order {tags}`math, number systems`
: `Int.decNonneg` decides {term}`nonnegativity <Integer nonnegativity>` by cases: on `ofNat n` it is `isTrue (NonNeg.mk n)`, and on `negSucc n` it is `isFalse _`, a {term}`decision from a proof <Decision from a proof>`. `Int.decLe a b` is `decNonneg (b − a)`, which decides the {term}`integer order` $a \le b$, and `Int.decLt a b` is `decNonneg (b − (a + 1))`, which decides the {term}`integer strict order` $a < b$. Both make the comparison a {term}`decidable proposition <Decidable proposition>`, using {term}`integer subtraction`, {term}`integer addition` and the {term}`integer one <Integer zero and one>`.

Integer difference of naturals {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, the {term}`integer <Integer>` `Int.subNatNat m n`, which stands for $m - n$, is defined by cases on the truncated {term}`difference <Natural number subtraction>` $n - m$: if $n - m = \mathrm{zero}$, it is `ofNat (m − n)`, and if $n - m = \mathrm{succ}\,k$, it is `negSucc k`.

Integer divisibility {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a \mid b$ is the {term}`existential quantifier <Existential quantifier>` $\exists c, b = a \cdot c$, using {term}`integer multiplication`.

Integer division {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a / b$ (Lean's `Int.ediv`) is defined by cases on both, using {term}`natural number division`, {term}`integer negation` and the {term}`integer zero <Integer zero and one>`: `ofNat m / ofNat n := ofNat (m / n)`, `ofNat m / negSucc n := −ofNat (m / succ n)`, `negSucc m / ofNat zero := 0`, `negSucc m / ofNat (succ n) := negSucc (m / succ n)`, and `negSucc m / negSucc n := ofNat (succ (m / succ n))`. So $a / 0 = 0$, and for $b > 0$ the quotient rounds down, so that $-1 / 2 = -1$.

Integer linear order {tags}`math, number systems`
: The instance `Int.instLinearOrder` of the {term}`linear order` class on the {term}`integers <Integer>` takes $\le$ from `Int.le` ({term}`integer order`) and $<$ from `Int.lt` ({term}`integer strict order`). It decides them with `Int.decLe` and `Int.decLt` ({term}`integer decidable order`) and equality with `Int.decEq` ({term}`integer decidable equality`), and keeps the class's defaults for `min`, `max` and `compare`.

Integer multiplication {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a \cdot b$ (Lean's `Int.mul`) is defined by cases on both, using {term}`natural number multiplication` and the {term}`negation of a natural number`: `ofNat m · ofNat n := ofNat (m · n)`, `ofNat m · negSucc n := negOfNat (m · succ n)`, `negSucc m · ofNat n := negOfNat (succ m · n)`, and `negSucc m · negSucc n := ofNat (succ m · succ n)`.

Integer negation {tags}`math, number systems`
: For an {term}`integer <Integer>` $a$, $-a$ (Lean's `Int.neg`) is defined by cases on $a$: $-(\mathtt{ofNat}\,n) :=$ `negOfNat n`, the {term}`negation of the natural number <Negation of a natural number>` $n$, and $-(\mathtt{negSucc}\,n) := \mathtt{ofNat}\,(\mathrm{succ}\,n)$.

Integer nonnegativity {tags}`math, number systems`
: `Int.NonNeg` is the inductive predicate on {term}`integers <Integer>` with the single constructor `NonNeg.mk (n : ℕ) : NonNeg (ofNat n)`: the integers of the form `ofNat n` are nonnegative. The kernel adds the recursor `NonNeg.rec`.

Integer order {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a \le b$ (Lean's `Int.le`) is `NonNeg (b − a)`, using {term}`nonnegativity <Integer nonnegativity>` and {term}`integer subtraction`.

Integer power {tags}`math, number systems`
: For an {term}`integer <Integer>` $a$ and a {term}`natural number <Natural number>` $n$, $a^n$ (Lean's `Int.pow`) is defined by cases on $a$, using the {term}`natural number power`: $(\mathtt{ofNat}\,m)^n := \mathtt{ofNat}\,(m^n)$, and $(\mathtt{negSucc}\,a')^n$ is `ofNat (natAbs (negSucc a') ^ n)` if $n \% 2 = \mathrm{zero}$, and its {term}`negation <Integer negation>` otherwise. The condition uses the {term}`remainder <Natural number remainder>`, {term}`if-then-else <If-then-else>` decided by {term}`natural number decidable equality`, and the {term}`absolute value <Integer absolute value>`.

Integer remainder {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a \% b$ (Lean's `Int.emod`) is defined by cases on $a$: `ofNat m % b := ofNat (m % natAbs b)` and `negSucc m % b := subNatNat (natAbs b) (succ (m % natAbs b))`, with the {term}`natural number remainder`, the {term}`integer absolute value` and the {term}`integer difference of naturals`.

Integer strict order {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a < b$ (Lean's `Int.lt`) is $a + 1 \le b$, using {term}`integer addition`, the {term}`integer one <Integer zero and one>` and the {term}`integer order`.

Integer subtraction {tags}`math, number systems`
: For {term}`integers <Integer>` $a$ and $b$, $a - b$ (Lean's `Int.sub`) is $a + -b$, using {term}`integer addition` and {term}`integer negation`.

Integer to natural number {tags}`math, number systems`
: For an {term}`integer <Integer>` $a$, `Int.toNat a` is the {term}`natural number <Natural number>` defined by cases on $a$: `toNat (ofNat n) := n` and `toNat (negSucc n) := zero`. Every negative integer goes to zero.

Integer zero and one {tags}`math, number systems`
: The {term}`integers <Integer>` $0$ and $1$ are `ofNat zero` and `ofNat (succ zero)`.

Integrable function {tags}`math, measure theory`
: A function $f$ is integrable for a {term}`measure` $\mu$, `Integrable f μ`, when it is {term}`almost everywhere strongly measurable` and has a {term}`finite integral` ({term}`conjunction`).

Integral of a simple function {tags}`math, measure theory`
: For a {term}`simple function` $f$ with values in the {term}`extended nonnegative real numbers <Extended nonnegative real number>` and a {term}`measure` $\mu$, `SimpleFunc.lintegral f μ := ∑ x ∈ f.range, x · μ (f ⁻¹' {x})`: each value times the measure of where it is taken ({term}`finite sum`, {term}`extended nonnegative real arithmetic`).

Integral on L1 {tags}`math, measure theory`
: Mathlib's `L1.integral` is the integral on `α →₁[μ] E` ({term}`Lp space`). It extends, by continuity, the integral of {term}`simple functions <Simple function>`, `SimpleFunc.integral μ f := ∑ x ∈ f.range, (μ (f ⁻¹' {x})).toReal • x` ({term}`finite sum`, {term}`measure`, {term}`extended nonnegative real number`), using that the target is complete ({term}`topology and limits`, {term}`completeness of the reals`). It is not expanded on this site.

Invertible element {tags}`math, linear algebra`
: For a type with a multiplication and a $1$, such as the square {term}`matrices <Matrix>` with the {term}`matrix multiplication` and the {term}`identity matrix`, an instance of the class `Invertible a` provides an element `⅟a` with `⅟a · a = 1` and `a · ⅟a = 1` ({term}`equality <Equality>`): an inverse of $a$.

Kernel {tags}`math, probability theory`
: For {term}`measurable spaces <Measurable space>` $\alpha$ and $\beta$, a kernel `Kernel α β` is a structure with a function `toFun` from $\alpha$ to the {term}`measures <Measure>` on $\beta$ that is a {term}`measurable function`. The measurable space on measures is the least one, a supremum in the {term}`complete lattice` of σ-algebras, that makes $\mu \mapsto \mu\,s$ measurable for each measurable $s$, each one the {term}`pulled-back sigma-algebra` of the {term}`Borel sigma-algebra`. A kernel is a measure that depends measurably on a parameter.

Kernel-independent functions {tags}`math, probability theory`
: Two functions $f$ and $g$ are independent for a {term}`kernel` $\kappa$ and a {term}`measure` $\mu$, `Kernel.IndepFun f g κ μ`, when the {term}`pulled-back sigma-algebras <Pulled-back sigma-algebra>` `comap f mβ` and `comap g mγ` are {term}`independent sigma-algebras`.

Lattice {tags}`math`
: For a type $\alpha$, an instance of the class `Lattice α` is a {term}`partial order` with operations $\sqcup$ (join) and $\sqcap$ (meet) such that $a \sqcup b$ is the least element above $a$ and $b$, and $a \sqcap b$ is the greatest element below both: $a \le a \sqcup b$, $b \le a \sqcup b$, and $a \le c \to b \le c \to a \sqcup b \le c$; $a \sqcap b \le a$, $a \sqcap b \le b$, and $a \le b \to a \le c \to a \le b \sqcap c$. A `DistribLattice` also has $(a \sqcup b) \sqcap (a \sqcup c) \le a \sqcup (b \sqcap c)$.

Lattice absolute value {tags}`math`
: For a {term}`lattice` with negation, Mathlib defines $\mathrm{abs}\,a := a \sqcup -a$. On the {term}`rational numbers <Rational number>` the lattice is the {term}`lattice of a linear order` for the {term}`rational linear order`, so $a \sqcup b = \max a\,b$, which is `if a ≤ b then b else a`, and $\mathrm{abs}\,a = \max a\,(-a)$, with {term}`rational negation` from the {term}`rational commutative ring`.

Lattice of a linear order {tags}`math`
: The instance `LinearOrder.toLattice` makes every {term}`linear order` a {term}`lattice`, with $a \sqcup b := \max a\,b$ and $a \sqcap b := \min a\,b$.

Least natural number with a property {tags}`math, number systems`
: For a predicate $p$ on the {term}`natural numbers <Natural number>` that is a {term}`decidable proposition` at each number, and a proof $h$ of $\exists n, p\,n$ ({term}`existential quantifier <Existential quantifier>`), `Nat.find h` is the `val` field of `Nat.findX h`, an element of the {term}`subtype <Subtype>` `{n // p n ∧ ∀ m < n, ¬p m}` ({term}`conjunction`, {term}`natural number strict order`, {term}`negation <Negation>`). `Nat.findX h` tests $0, 1, 2, \ldots$ in turn with {term}`if-then-else <If-then-else>`. It is defined by `WellFounded.fix` ({term}`accessibility`) for the relation that relates $n + 1$ to $n$ when $p$ fails at every $k \le n$ ({term}`natural number order`), which is well founded because $p$ holds at some number.

Lebesgue integral {tags}`math, measure theory`
: For a function $f$ to the {term}`extended nonnegative real numbers <Extended nonnegative real number>` and a {term}`measure` $\mu$, the Lebesgue integral `∫⁻ x, f x ∂μ` is `⨆ (g : α →ₛ ℝ≥0∞) (_ : g ≤ f), g.lintegral μ`, the supremum of the {term}`integrals of the simple functions <Integral of a simple function>` below $f$ ({term}`complete lattice`, {term}`extended nonnegative real arithmetic`).

Left-commutative function {tags}`math, linear algebra`
: For types $\alpha$ and $\beta$, a function $f : \alpha \to \beta \to \beta$ is left-commutative, `LeftCommutative f`, when $f\,a_1\,(f\,a_2\,b) = f\,a_2\,(f\,a_1\,b)$ for all $a_1, a_2 : \alpha$ and $b : \beta$ ({term}`equality <Equality>`). This Mathlib class has only that proof as its field, so it is a proposition.

Limit zero {tags}`math, number systems`
: An element $f$ of the {term}`Cauchy sequence type` tends to zero, `LimZero f`, when for every $\varepsilon > 0$ there is an index $i$ with $\mathrm{abs}\,(f\,j) < \varepsilon$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier>`, with the {term}`natural number order`, the {term}`lattice absolute value` and the {term}`rational linear order`).

Linear order {tags}`math`
: For a type $\alpha$, an instance of the class `LinearOrder α` provides relations $\le$ and $<$ on $\alpha$ with these laws: $a \le a$; $a \le b \to b \le c \to a \le c$; $a \le b \to b \le a \to a = b$; $a < b \leftrightarrow a \le b \land \lnot(b \le a)$; and $a \le b \lor b \le a$ (using {term}`equality <Equality>`, {term}`logical equivalence`, {term}`conjunction`, {term}`negation <Negation>` and {term}`disjunction`). It also provides {term}`decisions <Decidable proposition>` of $a \le b$, $a < b$ and $a = b$, and functions $\min$, $\max$ and `compare` with the laws $\min a\,b =$ `if a ≤ b then a else b`, $\max a\,b =$ `if a ≤ b then b else a` (an {term}`if-then-else <If-then-else>`), and `compare a b = compareOfLessAndEq a b` ({term}`comparison by less and equal`). By default $\min$, $\max$ and `compare` are defined as these right sides, so an instance that keeps the defaults gets the laws by definition.

Linear order of a lattice {tags}`math`
: `Lattice.toLinearOrder α` makes a {term}`lattice` $\alpha$ a {term}`linear order`, given that $a \le b \lor b \le a$ for all $a$ and $b$ (a {term}`disjunction`), and given {term}`decisions <Decidable proposition>` of $a = b$, $a \le b$ and $a < b$. Its $\max$ is $\sqcup$ and its $\min$ is $\sqcap$.

List {tags}`math, lean-lang, linear algebra`
: For a type $\alpha$, `List α` is the inductive type with the constructors `nil : List α`, written `[]`, and `cons : α → List α → List α`, where `cons a l` is written `a :: l`. The kernel adds the recursor `List.rec`, with `List.rec n c [] ≡ n` and `List.rec n c (a :: l) ≡ c a l (List.rec n c l)`. The list `a :: b :: c :: []` is written `[a, b, c]`.

List membership {tags}`math, lean-lang, linear algebra`
: For $a : \alpha$ and a {term}`list <List>` $l$, the proposition $a \in l$ (Lean's `List.Mem a l`) is the inductive family with two constructors: `head l : a ∈ a :: l`, and `tail b : a ∈ l → a ∈ b :: l`. The kernel adds the recursor `List.Mem.rec`. So $a \in l$ holds when $a$ is one of the entries of $l$.

List operations {tags}`math, lean-lang, linear algebra`
: Lean core defines these functions on {term}`lists <List>` by recursion on the first list: appending, `[] ++ l₂ := l₂` and `(a :: l₁) ++ l₂ := a :: (l₁ ++ l₂)`; mapping a function $f : \alpha \to \beta$ over a list, `map f [] := []` and `map f (a :: l) := f a :: map f l`; and folding a function $f : \alpha \to \beta \to \beta$ from the right, starting from $b : \beta$, `foldr f b [] := b` and `foldr f b (a :: l) := f a (foldr f b l)`. So `foldr f b [a₁, a₂, a₃]` is $f\,a_1\,(f\,a_2\,(f\,a_3\,b))$.

List permutation {tags}`math, lean-lang, linear algebra`
: For {term}`lists <List>` $l_1$ and $l_2$, the proposition $l_1 \sim l_2$ (Lean's `List.Perm l₁ l₂`) is the inductive family with four constructors: `nil : [] ~ []`; `cons x : l₁ ~ l₂ → x :: l₁ ~ x :: l₂`; `swap x y l : y :: x :: l ~ x :: y :: l`; and `trans : l₁ ~ l₂ → l₂ ~ l₃ → l₁ ~ l₃`. The kernel adds the recursor `List.Perm.rec`. $l_1 \sim l_2$ says that $l_2$ has the entries of $l_1$, each as often, in some order.

List without duplicates {tags}`math, lean-lang, linear algebra`
: For a relation $R$ on $\alpha$, `List.Pairwise R` is the inductive family of propositions on {term}`lists <List>` with two constructors: `nil : Pairwise R []`, and `cons : (∀ a' ∈ l, R a a') → Pairwise R l → Pairwise R (a :: l)` ({term}`list membership`). It says that $R\,x\,y$ holds for every entry $x$ and every later entry $y$. A list has no duplicates, `List.Nodup l`, when `Pairwise (· ≠ ·) l`, with {term}`negation <Negation>` and {term}`equality <Equality>`: every two entries at different positions differ.

Logical equivalence {tags}`math, lean-lang, logic`
: For propositions $a$ and $b$, $a \leftrightarrow b$ (Lean's `Iff a b`) is the structure with the single constructor `Iff.intro : (a → b) → (b → a) → (a ↔ b)`. Its fields `mp : a → b` and `mpr : b → a` are the two directions.

Lp function {tags}`math, measure theory`
: A function $f$ is in $L^p$ for a {term}`measure` $\mu$, `MemLp f p μ`, when `eLpNorm f p μ < ∞` ({term}`Lp seminorm`, {term}`extended nonnegative real arithmetic`). For $p = 2$ and a real $f$ this says that $f$ has a finite second moment.

Lp seminorm {tags}`math, measure theory`
: For a function $f$, an {term}`extended nonnegative real number` $p$ and a {term}`measure` $\mu$, `eLpNorm f p μ` is $\infty$ unless $f$ is {term}`almost everywhere strongly measurable`. Otherwise it is $0$ for $p = 0$, the essential supremum of $\|f\|_e$ for $p = \infty$, and `(∫⁻ a, ‖f a‖ₑ ^ p.toReal ∂μ) ^ (1 / p.toReal)` otherwise ({term}`if-then-else <If-then-else>`, {term}`classical decidability <Classical decidability>`, {term}`Lebesgue integral`, {term}`real norms`, {term}`real power`, {term}`topology and limits`). It is not expanded on this site.

Lp space {tags}`math, measure theory`
: Mathlib's `Lp E p μ` is the normed group of the classes, up to equality {term}`almost everywhere`, of the functions with finite {term}`Lp seminorm`, built as a {term}`quotient <Quotient>`; `α →₁[μ] E` is `Lp E 1 μ`, and `Integrable.toL1 f hf` is the class of an {term}`integrable function` $f$ ({term}`Lp function`). These definitions are not expanded on this site.

Matrix {tags}`math, linear algebra`
: For types $m$, $n$ and $\alpha$, `Matrix m n α := m → n → α`: a matrix $M$ assigns an entry $M\,i\,j : \alpha$ to each row index $i : m$ and column index $j : n$. `Matrix.of f` is the function $f : m \to n \to \alpha$ itself, seen as a matrix. A function $v : m \to \alpha$ is a vector. Over a {term}`commutative ring` $\alpha$, vectors and matrices are added, subtracted and negated entry by entry: $(M + N)\,i\,j := M\,i\,j + N\,i\,j$, $(M - N)\,i\,j := M\,i\,j - N\,i\,j$, $(-M)\,i\,j := -(M\,i\,j)$ and $0\,i\,j := 0$, and likewise $(v + w)\,i := v\,i + w\,i$ and so on for vectors.

Matrix multiplication {tags}`math, linear algebra`
: For {term}`matrices <Matrix>` over a {term}`commutative ring`, with {term}`finite types <Finite type>` of indices where a sum is taken, Mathlib defines three products with the {term}`dot product`. A matrix times a column vector is $(M *ᵥ v)\,i := (j \mapsto M\,i\,j) \dotv v$. A row vector times a matrix is $(v \vecmul M)\,j := v \dotv (i \mapsto M\,i\,j)$. The product of $M$ : `Matrix l m α` and $N$ : `Matrix m n α` is $(M * N)\,i\,k := (j \mapsto M\,i\,j) \dotv (j \mapsto N\,j\,k)$. Each product takes dot products of the rows of the left factor with the columns of the right one.

Matrix transpose {tags}`math, linear algebra`
: For a {term}`matrix <Matrix>` $M$ : `Matrix m n α`, the transpose $M^\top$ : `Matrix n m α` is `of (fun i j ↦ M j i)`: its rows are the columns of $M$.

Measurable function {tags}`math, measure theory`
: For {term}`measurable spaces <Measurable space>` on $\alpha$ and $\beta$, a function $f : \alpha \to \beta$ is measurable, `Measurable f`, when the preimage $f^{-1}\,t$ of every measurable set $t$ is measurable ({term}`set operations`).

Measurable space {tags}`math, measure theory`
: For a type $\alpha$, an instance of `MeasurableSpace α`, a σ-algebra, is a predicate `MeasurableSet'` on the {term}`sets <Set>` of elements of $\alpha$ that holds of $\emptyset$, of the complement of every set it holds of, and of the union $\bigcup_i f\,i$ of every sequence $f$ indexed by the {term}`natural numbers <Natural number>` of sets it holds of ({term}`set operations`). `MeasurableSet s` means `MeasurableSet' s` for the instance, and `MeasurableSet[m] s` for a given $m$.

Measure {tags}`math, measure theory`
: For a {term}`measurable space` on $\alpha$, a measure $\mu$ is a structure extending an {term}`outer measure` with two laws: $\mu\,(\bigcup_i f\,i) = \sum'_i \mu\,(f\,i)$ for every pairwise disjoint sequence of measurable sets, and `μ.trim ≤ μ`, so that $\mu$ is determined by its values on measurable sets ({term}`measure from an outer measure`, {term}`topology and limits`). For a {term}`set <Set>` $s$, $\mu\,s$ is the outer measure's value at $s$.

Measure from an outer measure {tags}`math, measure theory`
: For an {term}`outer measure` $m$ on a {term}`measurable space`, `OuterMeasure.trim m` is the outer measure whose value at $s$ is the infimum of $m$ over the measurable supersets of $s$ ({term}`complete lattice`), and `OuterMeasure.toMeasure m h` is the {term}`measure` that agrees with $m$ on measurable sets, for a proof $h$ that the measurable sets satisfy Carathéodory's criterion. These constructions are not expanded on this site.

Multiset {tags}`math, linear algebra`
: For a type $\alpha$, Lean core's {term}`setoid <Setoid>` `List.isSetoid α` relates two {term}`lists <List>` when one is a {term}`permutation <List permutation>` of the other, and Mathlib's type of multisets is its {term}`quotient <Quotient>`, `Multiset α := Quotient (List.isSetoid α)`: lists up to the order of their entries. A list $l$ gives the multiset `↑l := ⟦l⟧`. The empty multiset is `0 := ↑[]`, and `a ::ₘ s := Quot.liftOn s (fun l ↦ ↑(a :: l)) _` adds $a$ to $s$, where the proof `_` shows that $l_1 \sim l_2$ implies `↑(a :: l₁) = ↑(a :: l₂)`.

Multiset operations {tags}`math, linear algebra`
: Mathlib lifts the {term}`list operations <List operations>` to {term}`multisets <Multiset>` with the {term}`quotient lifts and maps`, each with a proof `_` that the result does not depend on the order of the entries. For multisets $s$ and $t$: `s + t := Quotient.liftOn₂ s t (fun l₁ l₂ ↦ ↑(l₁ ++ l₂)) _`; `map f s := Quot.liftOn s (fun l ↦ ↑(map f l)) _`; `a ∈ s := Quot.liftOn s (fun l ↦ a ∈ l) _` ({term}`list membership`); `Nodup s := Quot.liftOn s List.Nodup _` ({term}`list without duplicates`); and, for a {term}`left-commutative function` $f$, `foldr f b s := Quot.liftOn s (fun l ↦ foldr f b l) _`. By the kernel's computation rule, `↑l₁ + ↑l₂ ≡ ↑(l₁ ++ l₂)`, `map f ↑l ≡ ↑(map f l)` and `foldr f b ↑l ≡ foldr f b l`.

Multiset sum {tags}`math, linear algebra`
: For a {term}`commutative ring` $\alpha$, the sum of a {term}`multiset <Multiset>` $s$ of elements of $\alpha$ is `s.sum := foldr (· + ·) 0 s` ({term}`multiset operations`). The fold needs $+$ to be a {term}`left-commutative function`, and Mathlib's instance proves that it is, from the laws of the ring: $a_1 + (a_2 + b) = (a_1 + a_2) + b = (a_2 + a_1) + b = a_2 + (a_1 + b)$. So the sum of `↑[a₁, a₂, a₃]` is $a_1 + (a_2 + (a_3 + 0))$. Mathlib asks only that $\alpha$ be an additive commutative monoid.

Natural number {tags}`math, lean-lang, number systems`
: The type `Nat`, written $\mathbb N$, is the inductive type with the constructors `zero : ℕ` and `succ : ℕ → ℕ`. The kernel adds the recursor `Nat.rec`: for a type $C\,n$ given for each $n : \mathbb N$, from $z : C\,\mathrm{zero}$ and $s : (n : \mathbb N) \to C\,n \to C\,(\mathrm{succ}\,n)$ it gives `Nat.rec z s : (n : ℕ) → C n`, with `Nat.rec z s zero ≡ z` and `Nat.rec z s (succ n) ≡ s n (Nat.rec z s n)`. The numerals $0, 1, 2, \ldots$ stand for `zero`, `succ zero`, `succ (succ zero)`, ….

Natural number addition {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m + n$ (Lean's `Nat.add`) is defined by recursion on $n$: $m + \mathrm{zero} := m$ and $m + \mathrm{succ}\,n := \mathrm{succ}\,(m + n)$.

Natural number Boolean equality {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, the {term}`Boolean` `Nat.beq m n` is defined by recursion: it is `true` for zero and zero, it is `Nat.beq m n` for $\mathrm{succ}\,m$ and $\mathrm{succ}\,n$, and it is `false` when exactly one of the two is zero.

Natural number Boolean order {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, the {term}`Boolean` `Nat.ble m n` is defined by recursion: it is `true` for zero and every $n$, `false` for $\mathrm{succ}\,m$ and zero, and `Nat.ble m n` for $\mathrm{succ}\,m$ and $\mathrm{succ}\,n$.

Natural number decidable equality {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, `Nat.decEq m n : Decidable (m = n)` is `⟨Nat.beq m n, _⟩`, which decides the {term}`equality <Equality>` $m = n$ with the {term}`Boolean equality <Natural number Boolean equality>`. The proof `_` is a proof of the {term}`Boolean reflection` `Bool.Reflects (Nat.beq m n) (m = n)`, which makes $m = n$ a {term}`decidable proposition <Decidable proposition>`.

Natural number decidable order {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, `Nat.decLe m n : Decidable (m ≤ n)` is `⟨Nat.ble m n, _⟩`, which decides the {term}`order <Natural number order>` $m \le n$ with the {term}`Boolean order <Natural number Boolean order>`, where `_` is a proof of `Bool.Reflects (Nat.ble m n) (m ≤ n)`. `Nat.decLt m n` is `Nat.decLe (succ m) n`, which decides the {term}`strict order <Natural number strict order>` $m < n$. Both make the comparison a {term}`decidable proposition <Decidable proposition>`.

Natural number divisibility {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m \mid n$ ("$m$ divides $n$") is the {term}`existential quantifier <Existential quantifier>` $\exists c, n = m \cdot c$, using {term}`multiplication <Natural number multiplication>`.

Natural number division {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $x$ and $y$, $x / y$ (Lean's `Nat.div`) is `if 0 < y then Nat.div.go y x else zero`, using {term}`if-then-else <If-then-else>` and the {term}`strict order <Natural number strict order>`. Here `Nat.div.go y x` counts how many times $y$ can be subtracted from $x$ while $y \le x$, by structural recursion on a bound for $x$, as for the {term}`remainder <Natural number remainder>`. So $x / 0 = 0$: division by zero is defined, and gives zero.

Natural number linear order {tags}`math, number systems`
: The instance `Nat.instLinearOrder` of the {term}`linear order` class on the {term}`natural numbers <Natural number>` takes $\le$ from `Nat.le` ({term}`natural number order`) and $<$ from `Nat.lt` ({term}`natural number strict order`). It decides them with `Nat.decLe` and `Nat.decLt` ({term}`natural number decidable order`) and equality with `Nat.decEq` ({term}`natural number decidable equality`), and keeps the class's defaults for `min`, `max` and `compare`. Its proof fields are the laws of the order on ℕ from Lean's core library.

Natural number multiplication {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m \cdot n$ (Lean's `Nat.mul`) is defined by recursion on $n$: $m \cdot \mathrm{zero} := \mathrm{zero}$ and $m \cdot \mathrm{succ}\,n := m \cdot n + m$, using {term}`addition <Natural number addition>`.

Natural number order {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $n$ and $m$, $n \le m$ (Lean's `Nat.le n m`) is the inductive proposition with the constructors `Nat.le.refl : n ≤ n` and `Nat.le.step : n ≤ m → n ≤ succ m`: $n \le m$ when $m$ is reached from $n$ by finitely many steps of `succ`. The kernel adds the recursor `Nat.le.rec`, which proves a property of every $m$ with $n \le m$ from the property of $n$ and a step from $m$ to $\mathrm{succ}\,m$. $m \ge n$ means $n \le m$.

Natural number power {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m^n$ (Lean's `Nat.pow`) is defined by recursion on $n$: $m^{\mathrm{zero}} := \mathrm{succ}\,\mathrm{zero}$ and $m^{\mathrm{succ}\,n} := m^n \cdot m$, using {term}`multiplication <Natural number multiplication>`.

Natural number remainder {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $n$ and $m$, $n \% m$ (Lean's `Nat.mod`) is defined by $\mathrm{zero} \% m := \mathrm{zero}$ and $\mathrm{succ}\,k \% m :=$ `if m ≤ succ k then Nat.modCore (succ k) m else succ k`, using {term}`if-then-else <If-then-else>` and the {term}`order <Natural number order>` on $\mathbb N$. Here `Nat.modCore x y` subtracts $y$ from $x$, with truncated {term}`subtraction <Natural number subtraction>`, as long as $0 < y \le x$, and returns what is left. It is defined by structural recursion on a bound for $x$: an extra argument, a natural number above $x$, that decreases by one at each step. For $m = 0$ nothing is subtracted, so $n \% 0 = n$.

Natural number strict order {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $n$ and $m$, $n < m$ (Lean's `Nat.lt`) is $\mathrm{succ}\,n \le m$, using the {term}`order <Natural number order>` on $\mathbb N$. $m > n$ means $n < m$.

Natural number subtraction {tags}`math, number systems`
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m - n$ (Lean's `Nat.sub`) is defined by recursion on $n$: $m - \mathrm{zero} := m$ and $m - \mathrm{succ}\,n := \mathrm{pred}\,(m - n)$, using the {term}`predecessor <Predecessor>`. The subtraction is truncated: since $\mathrm{pred}\,\mathrm{zero} = \mathrm{zero}$, $m - n = \mathrm{zero}$ whenever $n \ge m$, so that $3 - 5 = 0$.

Negation {tags}`math, lean-lang, logic`
: For a proposition $a$, the negation $\lnot a$ is $a \to$ {term}`False`: a proof of $\lnot a$ turns every proof of $a$ into a proof of `False`. For $a, b : \alpha$, $a \ne b$ is $\lnot(a = b)$, the negation of an {term}`equality <Equality>`.

Negation of a natural number {tags}`math, number systems`
: For a {term}`natural number <Natural number>` $n$, the {term}`integer <Integer>` `Int.negOfNat n`, which stands for $-n$, is defined by recursion on $n$: `negOfNat zero := 0` and `negOfNat (succ m) := negSucc m`, using the {term}`integer zero <Integer zero and one>`.

Nonempty type {tags}`math, lean-lang`
: For a type $\alpha$, `Nonempty α` is the inductive proposition with the single constructor `Nonempty.intro (val : α) : Nonempty α`. It says that $\alpha$ has an element without providing one: like every proposition, its recursor only produces proofs.

Nonnegative rational {tags}`math, number systems`
: The type `NNRat`, written $\mathbb Q_{\ge 0}$, is the {term}`subtype <Subtype>` `{q : ℚ // 0 ≤ q}` of {term}`rational numbers <Rational number>` that are at least the {term}`rational zero <Rational numerals>` in the {term}`rational order`.

Nonnegative real number {tags}`math, number systems`
: The type `NNReal`, written $\mathbb R_{\ge 0}$, is the {term}`subtype` `{r : ℝ // 0 ≤ r}` of the {term}`real numbers <Real number>`. Its $0$, $1$, $+$, $\cdot$ and $\le$ are those of $\mathbb R$ ({term}`real commutative ring`, {term}`real linear order`), and its `sSup` and `sInf` come from the {term}`real conditionally complete linear order`. `Real.toNNReal r := ⟨max r 0, _⟩` sends a negative number to $0$.

Option type {tags}`math, lean-lang`
: For a type $\alpha$, `Option α` is the inductive type with the constructors `none : Option α` and `some : α → Option α`. The kernel adds the recursor `Option.rec`. It is $\alpha$ with one extra element.

Ordering {tags}`math, lean-lang`
: The type `Ordering` is the inductive type with the three constructors `lt`, `eq` and `gt`, the possible results of comparing two elements.

Outer measure {tags}`math, measure theory`
: For a type $\alpha$, an outer measure is a structure with a function `measureOf` from the {term}`sets <Set>` of elements of $\alpha$ to the {term}`extended nonnegative real numbers <Extended nonnegative real number>`, with `measureOf ∅ = 0`, $s_1 \subseteq s_2 \to$ `measureOf s₁ ≤ measureOf s₂`, and `measureOf (⋃ i, s i) ≤ ∑' i, measureOf (s i)` for every pairwise disjoint sequence $s$ ({term}`set operations`, {term}`topology and limits`).

Partial order {tags}`math`
: For a type $\alpha$, an instance of the class `PartialOrder α` provides relations $\le$ and $<$ on $\alpha$ with these laws: $a \le a$; $a \le b \to b \le c \to a \le c$; $a < b \leftrightarrow a \le b \land \lnot(b \le a)$; and $a \le b \to b \le a \to a = b$ (using {term}`equality <Equality>`, {term}`logical equivalence`, {term}`conjunction` and {term}`negation <Negation>`). Unlike a {term}`linear order`, it need not have $a \le b \lor b \le a$.

Positive definite matrix {tags}`math, linear algebra`
: A square real {term}`matrix <Matrix>` $M$ : `Matrix n n ℝ`, with $n$ a {term}`finite type`, is positive definite, `M.PosDef`, when it is {term}`Hermitian <Hermitian matrix>` (symmetric) and $0 < x \dotv M *ᵥ x$ for every vector $x : n \to \mathbb R$ with $x \ne 0$ ({term}`dot product`, {term}`matrix multiplication`, {term}`real order`, {term}`negation <Negation>`). Mathlib's definition allows entries in other ordered rings with a `star` and index types that are not finite, and quantifies over the vectors with finitely many nonzero entries. For real matrices with a finite type of indices, `Matrix.posDef_iff_dotProduct_mulVec` shows that it says the same.

Positive semidefinite matrix {tags}`math, linear algebra`
: A square real {term}`matrix <Matrix>` $M$ : `Matrix n n ℝ`, with $n$ a {term}`finite type`, is positive semidefinite, `M.PosSemidef`, when it is {term}`Hermitian <Hermitian matrix>` (symmetric) and $0 \le x \dotv M *ᵥ x$ for every vector $x : n \to \mathbb R$ ({term}`dot product`, {term}`matrix multiplication`, {term}`real order`). Mathlib's definition allows entries in other ordered rings with a `star` and index types that are not finite, and quantifies over the vectors with finitely many nonzero entries. For real matrices with a finite type of indices, `Matrix.posSemidef_iff_dotProduct_mulVec` shows that it says the same.

Predecessor {tags}`math, number systems`
: For a {term}`natural number <Natural number>` $n$, `Nat.pred n` is defined by recursion on $n$: $\mathrm{pred}\,\mathrm{zero} := \mathrm{zero}$ and $\mathrm{pred}\,(\mathrm{succ}\,n) := n$.

Probability measure {tags}`math, probability theory`
: A {term}`measure` $\mu$ is a probability measure, `IsProbabilityMeasure μ`, when $\mu$ `univ` $= 1$ ({term}`set operations`, {term}`extended nonnegative real arithmetic`). It is a class of proofs, so it is a proposition.

Pulled-back sigma-algebra {tags}`math, measure theory`
: For $f : \alpha \to \beta$ and a {term}`measurable space` $m$ on $\beta$, `MeasurableSpace.comap f m` is the measurable space on $\alpha$ whose measurable sets are the preimages $f^{-1}\,s'$ of the sets $s'$ measurable for $m$ ({term}`set operations`, {term}`existential quantifier <Existential quantifier>`, {term}`conjunction`). Its closure under countable unions chooses a preimage for each set, with `Classical.axiom_of_choice`.

Quotient {tags}`math, lean-lang, set theory`
: For a {term}`setoid <Setoid>` $s$ on a type $\alpha$, the quotient type `Quotient s` is `Quot s.r`, the kernel's quotient of $\alpha$ by the relation of $s$. The element of `Quotient s` that $a : \alpha$ maps to is written `⟦a⟧` and is `Quot.mk s.r a`. A function $f : \alpha \to \beta$ with $f\,a = f\,b$ whenever $a \approx b$ passes to `Quotient.lift f h : Quotient s → β`, which is `Quot.lift f h`, where $h$ is a proof of that condition. `Quotient.liftOn q f h` is `Quotient.lift f h q`, the same function with its argument first. `Quotient.ind` is `Quot.ind`: a property of the elements of `Quotient s` that holds of `⟦a⟧` for every $a : \alpha$ holds of every element.

Quotient lifts and maps {tags}`math, lean-lang, set theory`
: For {term}`setoids <Setoid>` on types $\alpha$ and $\alpha'$, a function $f : \alpha \to \alpha' \to \beta$, and a proof $h$ that $a_1 \approx b_1$ and $a_2 \approx b_2$ imply $f\,a_1\,a_2 = f\,b_1\,b_2$, the two-argument lift `Quotient.lift₂ f h q₁ q₂` is `Quotient.lift (fun a ↦ Quotient.lift (f a) _ q₂) _ q₁`, where the two proofs `_` are built from $h$, and `Quotient.liftOn₂ q₁ q₂ f h` is `Quotient.lift₂ f h q₁ q₂`. For a function $f : \alpha \to \beta$ between types with setoids and a proof $h$ that $a \approx b$ implies $f\,a \approx f\,b$, `Quotient.map f h` is `Quot.map f h`, which is `Quot.lift (fun a ↦ ⟦f a⟧) _`, a function between the {term}`quotients <Quotient>`. `Quotient.map₂ f h` is `Quotient.lift₂ (fun a b ↦ ⟦f a b⟧) _`, for a function of two arguments. By the kernel's computation rule, `Quotient.liftOn₂ ⟦a⟧ ⟦b⟧ f h ≡ f a b`, `Quotient.map f h ⟦a⟧ ≡ ⟦f a⟧` and `Quotient.map₂ f h ⟦a⟧ ⟦b⟧ ≡ ⟦f a b⟧`. `Quotient.map` and `Quotient.map₂` are Mathlib's, and the rest is Lean core's.

Rational addition {tags}`math, number systems`
: For {term}`rational numbers <Rational number>` $a$ and $b$, let $g := \gcd\,a.\mathrm{den}\,b.\mathrm{den}$ (the {term}`greatest common divisor`). If $g = 1$, then $a + b$ (Lean's `Rat.add`) is $\langle a.\mathrm{num} \cdot b.\mathrm{den} + b.\mathrm{num} \cdot a.\mathrm{den},\ a.\mathrm{den} \cdot b.\mathrm{den}\rangle$. Otherwise it is `maybeNormalize N ((a.den / g) · b.den) g₁` ({term}`normalization <Rational normalization>`), where $N := a.\mathrm{num} \cdot (b.\mathrm{den}/g) + b.\mathrm{num} \cdot (a.\mathrm{den}/g)$ and $g_1 := \gcd\,(\mathtt{natAbs}\,N)\,g$. The denominators are cast to integers with `ofNat` in the numerators. The operations are {term}`integer addition`, {term}`integer multiplication`, {term}`natural number multiplication` and {term}`natural number division`, and the case split is an {term}`if-then-else <If-then-else>`.

Rational Boolean order {tags}`math, number systems`
: For {term}`rational numbers <Rational number>` $a$ and $b$, the {term}`Boolean` `Rat.blt a b` decides $a < b$ by the signs of the numerators where it can: it is `true` if $a.\mathrm{num} < 0 \le b.\mathrm{num}$; otherwise, if $a.\mathrm{num} = 0$, it is `decide (0 < b.num)`; otherwise it is `false` if $0 < a.\mathrm{num}$ and $b.\mathrm{num} \le 0$; and otherwise it is `decide (a.num · ofNat b.den < b.num · ofNat a.den)`. The conditions are {term}`decidable propositions <Decidable proposition>` from the {term}`integer decidable order` and {term}`integer decidable equality`, combined with {term}`Boolean and`, and the cases are an {term}`if-then-else <If-then-else>`.

Rational commutative ring {tags}`math, number systems`
: The instance `Rat.commRing` of the {term}`commutative ring` class on the {term}`rational numbers <Rational number>` takes $0$, $1$ ({term}`rational numerals`), $+$ ({term}`rational addition`), $\cdot$ ({term}`rational multiplication`), $-a$ ({term}`rational negation`) and $a - b$ ({term}`rational subtraction`) from `Rat`. It sets `nsmul n q := natCast n · q`, `zsmul z q := ofInt z · q`, `npow n q := q ^ n` (the {term}`rational power`), `natCast n := ofInt (ofNat n)` and `intCast := Rat.ofInt`. In Mathlib it is assembled from `Rat.addCommGroup` and `Rat.commMonoid`.

Rational decidable order {tags}`math, number systems`
: `Rat.instDecidableLe a b` and `Rat.instDecidableLt a b` decide the {term}`rational order` $a \le b$ and $a < b$ by deciding the {term}`equality <Equality>` of the {term}`Booleans <Boolean>` that define them. Equality of {term}`rational numbers <Rational number>` is decided by {term}`integer decidable equality` on the numerators, then {term}`natural number decidable equality` on the denominators, with an {term}`if-then-else <If-then-else>`. All three make the comparison a {term}`decidable proposition <Decidable proposition>`.

Rational division {tags}`math, number systems`
: For {term}`rational numbers <Rational number>` $a$ and $b$, $a / b$ (Lean's `Rat.div`) is $a \cdot b^{-1}$, using {term}`rational multiplication` and the {term}`rational inverse`. So $a / 0 = a \cdot 0 = 0$.

Rational field {tags}`math, number systems`
: The instance `Rat.instField` of the {term}`field` class on the {term}`rational numbers <Rational number>` extends the {term}`rational commutative ring` with $a^{-1}$ := `Rat.inv` (the {term}`rational inverse`), $a / b$ := `Rat.div` ({term}`rational division`), `zpow z q := Rat.zpow q z` (the {term}`rational power`), `ratCast q := q`, `nnratCast q := q.val` for a {term}`nonnegative rational`, `qsmul q a := q · a` and `nnqsmul q a := q.val · a`, with {term}`rational multiplication`. In Mathlib it is assembled from `Rat.commRing` and `Rat.commGroupWithZero`.

Rational floor {tags}`math, number systems`
: For a {term}`rational number` $q$, `Rat.floor q` is `if q.den = 1 then q.num else q.num / ofNat q.den`, an {term}`integer <Integer>`, with {term}`if-then-else <If-then-else>`, {term}`natural number decidable equality` for the condition, and {term}`integer division`.

Rational floor ring {tags}`math, number systems`
: The instance `FloorRing ℚ` is `FloorRing.ofFloor ℚ Rat.floor _`, of the {term}`floor ring` class for the {term}`rational linear order` and the {term}`rational commutative ring`. Its floor is the {term}`rational floor`, and its ceiling is `ceil q := −Rat.floor (−q)`, with {term}`rational negation` and {term}`integer negation`. The omitted argument is a proof that $z \le$ `Rat.floor q` $\leftrightarrow$ `ofInt z` $\le q$ for every integer $z$, which Lean's core library calls `Rat.le_floor_iff`.

Rational inverse {tags}`math, number systems`
: For a {term}`rational number` $a$, $a^{-1}$ (Lean's `Rat.inv`) is $\langle -\mathtt{ofNat}\,a.\mathrm{den},\ \mathtt{natAbs}\,a.\mathrm{num}\rangle$ if $a.\mathrm{num} < 0$, $\langle \mathtt{ofNat}\,a.\mathrm{den},\ \mathtt{natAbs}\,a.\mathrm{num}\rangle$ if $0 < a.\mathrm{num}$, and $a$ otherwise, using {term}`if-then-else <If-then-else>` decided by the {term}`integer decidable order`. So $0^{-1} = 0$: the inverse of zero is defined, and is zero.

Rational linear order {tags}`math, number systems`
: The instance `Rat.linearOrder` of the {term}`linear order` class on the {term}`rational numbers <Rational number>` takes $\le$ and $<$ from the {term}`rational order`, decides them and equality by the {term}`rational decidable order`, and uses the class's own definitions of $\min$, $\max$ and `compare`.

Rational multiplication {tags}`math, number systems`
: For {term}`rational numbers <Rational number>` $a$ and $b$, let $g_1 := \gcd\,(\mathtt{natAbs}\,a.\mathrm{num})\,b.\mathrm{den}$ and $g_2 := \gcd\,(\mathtt{natAbs}\,b.\mathrm{num})\,a.\mathrm{den}$ (the {term}`greatest common divisor`). Then $a \cdot b$ (Lean's `Rat.mul`) is $\langle (a.\mathrm{num} / g_1) \cdot (b.\mathrm{num} / g_2),\ (a.\mathrm{den} / g_2) \cdot (b.\mathrm{den} / g_1)\rangle$, using {term}`integer division`, {term}`integer multiplication`, {term}`natural number division` and {term}`natural number multiplication`.

Rational negation {tags}`math, number systems`
: For a {term}`rational number` $a$, $-a$ (Lean's `Rat.neg`) is $\langle -a.\mathrm{num},\ a.\mathrm{den}\rangle$, using {term}`integer negation`.

Rational normalization {tags}`math, number systems`
: For an {term}`integer <Integer>` $n$ and {term}`natural numbers <Natural number>` $d$ and $g$, where $g$ divides $n$ and $d$, `Rat.maybeNormalize n d g` is $\langle n, d\rangle$ if $g = 1$, and $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$ otherwise, using {term}`if-then-else <If-then-else>`, {term}`integer division` and {term}`natural number division`. It also takes proofs that the result is a valid {term}`rational number`. For $d \ne \mathrm{zero}$, `Rat.normalize n d` is `maybeNormalize n d (gcd (natAbs n) d)`, which divides $n$ and $d$ by their {term}`greatest common divisor`: the fraction $n/d$ in lowest terms.

Rational number {tags}`math, number systems`
: The type `Rat`, written $\mathbb Q$, is the structure with four fields: a numerator `num : ℤ`, a denominator `den : ℕ`, a proof `den_nz : den ≠ zero`, and a proof `reduced : Nat.Coprime (natAbs num) den`. So a rational number is a fraction $\mathrm{num}/\mathrm{den}$ in lowest terms with a positive denominator, built from an {term}`integer <Integer>`, a {term}`natural number <Natural number>`, {term}`negation <Negation>`, {term}`equality <Equality>`, the {term}`absolute value <Integer absolute value>` and {term}`coprimality <Coprime>`. We write $\langle n, d\rangle$ for the rational with numerator $n$ and denominator $d$, leaving out the proofs. The kernel adds the recursor `Rat.rec`, with `Rat.rec f ⟨n, d, h, c⟩ ≡ f n d h c`.

Rational numerals {tags}`math, number systems`
: For an {term}`integer <Integer>` $z$, `Rat.ofInt z` is the {term}`rational number` $\langle z, 1\rangle$. For a {term}`natural number <Natural number>` $n$, `natCast n` is `ofInt (ofNat n)`. The rationals $0$ and $1$ are `natCast zero` and `natCast (succ zero)`.

Rational order {tags}`math, number systems`
: For {term}`rational numbers <Rational number>` $a$ and $b$, $a \le b$ is `Rat.blt b a = false` and $a < b$ is `Rat.blt a b = true`, using the {term}`rational Boolean order`.

Rational power {tags}`math, number systems`
: For a {term}`rational number` $q$ and a {term}`natural number <Natural number>` $n$, $q^n$ (Lean's `Rat.pow`) is $\langle q.\mathrm{num}^n,\ q.\mathrm{den}^n\rangle$, using the {term}`integer power` and the {term}`natural number power`. For an {term}`integer <Integer>` exponent, `Rat.zpow q (ofNat n)` is $q^n$ and `Rat.zpow q (negSucc n)` is $(q^{\mathrm{succ}\,n})^{-1}$, using the {term}`rational inverse`.

Rational subtraction {tags}`math, number systems`
: For {term}`rational numbers <Rational number>` $a$ and $b$, $a - b$ (Lean's `Rat.sub`) is computed as in {term}`rational addition`, with {term}`integer subtraction` in place of addition in the numerator: with $g = 1$ it is $\langle a.\mathrm{num} \cdot b.\mathrm{den} - b.\mathrm{num} \cdot a.\mathrm{den},\ a.\mathrm{den} \cdot b.\mathrm{den}\rangle$.

Real arithmetic {tags}`math, number systems`
: The operations on {term}`real numbers <Real number>` are those of the {term}`Cauchy completion operations`, wrapped by the constructor: $0 := \langle 0\rangle$, $1 := \langle 1\rangle$, $\langle a\rangle + \langle b\rangle := \langle a + b\rangle$, $-\langle a\rangle := \langle -a\rangle$, $\langle a\rangle \cdot \langle b\rangle := \langle a \cdot b\rangle$ and $a - b := a + -b$. The casts are `natCast n := ⟨n⟩`, `intCast z := ⟨z⟩`, `ratCast q := ⟨q⟩` and `nnratCast q := ⟨q⟩`, from the casts of the completion, for a {term}`natural number <Natural number>` $n$, an {term}`integer <Integer>` $z$, a {term}`rational number` $q$ and a {term}`nonnegative rational` $q$. Mathlib makes the definitions of $0$, $1$, $+$, $-a$ and $\cdot$ private, so that they are used only through the instances; the subtraction and the casts are public instances.

Real commutative ring {tags}`math, number systems`
: The instance `Real.commRing` of the {term}`commutative ring` class on the {term}`real numbers <Real number>` takes $0$, $1$, $+$, $\cdot$, $-a$, $a - b$, `natCast` and `intCast` from the {term}`real arithmetic`. It sets `npow := npowRec`, `nsmul := nsmulRec` and `zsmul := zsmulRec`, defined by recursion on the {term}`natural number <Natural number>`: `npowRec zero a := 1` and `npowRec (succ n) a := npowRec n a · a`, and likewise for the others, with $0$ and $+$ for `nsmulRec`, and with negation for the `negSucc` case of `zsmulRec`, as in the {term}`integer <Integer>` laws of a commutative ring.

Real conditionally complete linear order {tags}`math, number systems`
: The instance of the {term}`conditionally complete linear order` class on the {term}`real numbers <Real number>` is built from the {term}`real linear order` and the {term}`real lattice`, with `sSup` and `sInf` from the {term}`real supremum and infimum`.

Real field {tags}`math, number systems`
: The instance `Real.instField` of the {term}`field` class on the {term}`real numbers <Real number>` extends the {term}`real commutative ring` with $a^{-1}$ := `Real.inv′` (the {term}`real inverse`), $a / b := a \cdot b^{-1}$, the default `zpow` of `DivInvMonoid` (powers $a^n$ for `ofNat n`, and $(a^{\mathrm{succ}\,n})^{-1}$ for `negSucc n`), `ratCast q := ⟨q⟩` and `nnratCast q := ⟨q⟩` from the {term}`real arithmetic`, `qsmul q a := ratCast q · a`, and `nnqsmul q a := nnratCast q · a`, for a {term}`rational number` or a {term}`nonnegative rational` $q$.

Real floor {tags}`math, number systems`
: The instance `FloorRing ℝ` is `Archimedean.floorRing ℝ`, which Mathlib defines as `FloorRing.ofBounded ℝ exists_nat_ge`, of the {term}`floor ring` class for the {term}`real linear order` and the {term}`real commutative ring`. The floor of a {term}`real number` $x$ is `Classical.choose (exists_floor′ x _ _)` ({term}`Classical choose`): an {term}`integer <Integer>` $f$ with $z \le f \leftrightarrow \mathtt{intCast}\,z \le x$ for every integer $z$. The two omitted arguments are integers below and above $x$, obtained from natural numbers above $-x$ and above $x$. The ceiling of $x$ is $-\lfloor -x\rfloor$ ({term}`integer negation`). The floor is `noncomputable`.

Real from a Cauchy sequence {tags}`math, number systems`
: For an element $f$ of the {term}`Cauchy sequence type`, `Real.mk f` is the {term}`real number` $\langle \mathtt{mk}\,f\rangle$, where `mk f` is the class of $f$ in the {term}`Cauchy completion`.

Real inverse {tags}`math, number systems`
: For a {term}`real number` $\langle a\rangle$, `Real.inv′ ⟨a⟩` is $\langle a^{-1}\rangle$, with the {term}`Cauchy completion inverse`. Like that inverse, it is `noncomputable`.

Real lattice {tags}`math, number systems`
: The instance of the `DistribLattice` class, a {term}`lattice` with the distributive law, on the {term}`real numbers <Real number>` takes $\sqcup$ and $\sqcap$ from the {term}`real lattice operations`, and its order from the {term}`real partial order`. Mathlib leaves this instance unnamed, and names its `Lattice` part `Real.lattice`.

Real lattice operations {tags}`math, number systems`
: On {term}`real numbers <Real number>`, $\langle ⟦f⟧\rangle \sqcup \langle ⟦g⟧\rangle := \langle ⟦f \sqcup g⟧\rangle$ and $\langle ⟦f⟧\rangle \sqcap \langle ⟦g⟧\rangle := \langle ⟦f \sqcap g⟧\rangle$, defined with `Quotient.map₂` ({term}`quotient lifts and maps`) from the {term}`Cauchy sequence lattice operations` on the {term}`Cauchy completion`. Like the {term}`real arithmetic`, they are private.

Real linear order {tags}`math, number systems`
: The instance `Real.linearOrder` of the {term}`linear order` class on the {term}`real numbers <Real number>` is `Lattice.toLinearOrder ℝ`, the {term}`linear order of a lattice` for the {term}`real lattice`. The decisions of $a = b$, $a \le b$ and $a < b$ come from {term}`classical decidability <Classical decidability>`, through `open scoped Classical`, so no program decides them.

Real norms {tags}`math, number systems`
: On the {term}`real numbers <Real number>`, the norm is $\|r\| := |r|$ ({term}`lattice absolute value`), the nonnegative norm is $\|r\|_+ := \langle |r|, \_\rangle$, a {term}`nonnegative real number`, and the extended norm is $\|r\|_e := \uparrow\|r\|_+$, an {term}`extended nonnegative real number`.

Real number {tags}`math, number systems`
: The type `Real`, written $\mathbb R$, is the structure with one field, `cauchy`, an element of the {term}`Cauchy completion` `CauSeq.Completion.Cauchy abs` of the {term}`rational numbers <Rational number>`, where $\mathrm{abs}$ is the {term}`lattice absolute value`. Its constructor is `ofCauchy`, and we write $\langle c\rangle$ for `ofCauchy c`. The kernel adds the recursor `Real.rec`, with `Real.rec f ⟨c⟩ ≡ f c`.

Real order {tags}`math, number systems`
: For {term}`real numbers <Real number>` $\langle x\rangle$ and $\langle y\rangle$, `Real.lt ⟨x⟩ ⟨y⟩` is `Quotient.liftOn₂ x y (f g ↦ f < g)`: the {term}`order on sequences <Cauchy sequence order>`, passed to the {term}`quotient <Quotient>` with the {term}`two-argument lift <Quotient lifts and maps>`. Then $x \le y$ is the {term}`disjunction` $x < y \lor x = y$, with {term}`equality <Equality>`.

Real partial order {tags}`math, number systems`
: The instance `Real.partialOrder` of the {term}`partial order` class on the {term}`real numbers <Real number>` takes $\le$ and $<$ from the {term}`real order`.

Real power {tags}`math, number systems`
: For an {term}`extended nonnegative real number` $x$ and a {term}`real number` $y$, $x^y$ (`ENNReal.rpow`) treats $0$ and $\infty$ by cases and is otherwise `NNReal.rpow`, which comes from `Real.rpow`, which Mathlib defines through the complex power `Complex.cpow` and the complex exponential `Complex.exp`. This chain is not expanded on this site.

Real supremum and infimum {tags}`math, number systems`
: For a {term}`set <Set>` $s$ of {term}`real numbers <Real number>`, `sSup s` is `Classical.choose` of the proof that $s$ has a least upper bound if $s$ is nonempty and bounded above, and $0$ otherwise, with {term}`upper and lower bounds`, {term}`if-then-else <If-then-else>` and {term}`Classical choose`. The condition is decided by {term}`classical decidability <Classical decidability>`, so the definition is `noncomputable`. Then `sInf s` is `−sSup (−s)`, with {term}`real arithmetic` and the {term}`conjunction` "nonempty and bounded above" in the condition.

Set {tags}`math, set theory`
: For a type $\alpha$, `Set α` is the structure with one field, `Mem : α → Prop`, and the constructor `ofPred`: a set is a property of elements of $\alpha$. $a \in s$ means `s.Mem a`. The empty set $\emptyset$ is `ofPred (x ↦ False)`, using {term}`False`. For a type with negation, $-s$ is `ofPred (x ↦ −x ∈ s)`. $s$ is nonempty, `s.Nonempty`, when $\exists x, x \in s$ (an {term}`existential quantifier <Existential quantifier>`).

Set operations {tags}`math, set theory`
: For {term}`sets <Set>` $s, t$ of elements of $\alpha$: `univ := ofPred (x ↦ True)` ({term}`True`); $s \cap t$ and $s \cup t$ hold of $x$ when $x \in s$ and $x \in t$ ({term}`conjunction`), or $x \in s$ or $x \in t$ ({term}`disjunction`); $s \subseteq t$ means $x \in s \to x \in t$ for every $x$; for $f : \alpha \to \beta$ and a set $t$ of elements of $\beta$, the preimage is $f^{-1}\,t :=$ `ofPred (x ↦ f x ∈ t)`; `{a}` holds of $a$ alone ({term}`equality <Equality>`); `Set.range f` holds of $y$ when $f\,x = y$ for some $x$ ({term}`existential quantifier <Existential quantifier>`); $\bigcup_i s_i$ holds of $x$ when $x \in s_i$ for some $i$, and $\bigcup_0 S$ when $x$ is in some member of $S$. Two sets are `Disjoint` when they have no common element ({term}`negation <Negation>`), and a family is `Pairwise` disjoint when $s_i$ and $s_j$ are disjoint for all $i \neq j$.

Setoid {tags}`math, lean-lang, set theory`
: A setoid on a type $\alpha$ is a relation on $\alpha$, written $a \approx b$, together with a proof that it is an equivalence relation: $x \approx x$ for every $x$, $x \approx y$ implies $y \approx x$, and $x \approx y$ and $y \approx z$ imply $x \approx z$. In Lean it is the class `Setoid α`, whose field `r : α → α → Prop` is the relation and whose field `iseqv` is the proof.

Simple function {tags}`math, measure theory`
: For a {term}`measurable space` on $\alpha$, a simple function `α →ₛ β` is a structure with a function `toFun : α → β` whose fiber `toFun ⁻¹' {x}` over every $x$ is measurable and whose range is finite ({term}`set operations`, {term}`finite sum`).

Strict ordered ring {tags}`math`
: For a {term}`commutative ring` $\alpha$ with an order, here always a {term}`linear order`, `IsStrictOrderedRing α` is the class of proofs of these laws: $a \le b \to a + c \le b + c$ and $a \le b \to c + a \le c + b$; $a + b \le a + c \to b \le c$ and $b + a \le c + a \to b \le c$; $0 \le 1$; $\exists\,a\,b, a \ne b$ (an {term}`existential quantifier <Existential quantifier>`, with {term}`negation <Negation>` and {term}`equality <Equality>`); $0 < a \to b < c \to a \cdot b < a \cdot c$; and $0 < c \to a < b \to a \cdot c < b \cdot c$. Mathlib assembles it from `IsOrderedCancelAddMonoid`, `ZeroLEOneClass`, `Nontrivial`, `PosMulStrictMono` and `MulPosStrictMono`, and the second law of each additive pair has a default proof from the first, by commutativity of $+$. It has no operations of its own, so it is a proposition: the ring and the order fit together.

Strongly measurable {tags}`math, measure theory`
: A function $f$ is strongly measurable, `StronglyMeasurable f`, when some sequence $fs$ of {term}`simple functions <Simple function>`, indexed by the {term}`natural numbers <Natural number>`, has `Tendsto (n ↦ fs n x) atTop (𝓝 (f x))` for every $x$ ({term}`topology and limits`, {term}`existential quantifier <Existential quantifier>`).

Submatrix {tags}`math, linear algebra`
: For a {term}`matrix <Matrix>` $M$ : `Matrix m n α` and functions $r : l \to m$ and $c : o \to n$, `M.submatrix r c := of (fun i j ↦ M (r i) (c j))` : `Matrix l o α` takes its rows through $r$ and its columns through $c$.

Subtype {tags}`math, lean-lang, set theory`
: For a predicate $p : \alpha \to \mathrm{Prop}$, the subtype `{x : α // p x}` (Lean's `Subtype p`) is the structure with the fields `val : α` and `property : p val`. Its elements are the pairs `⟨a, h⟩` of an $a : \alpha$ and a proof $h$ of $p\,a$.

Sum of finite types {tags}`math, linear algebra`
: For {term}`finite types <Finite type>` $\alpha$ and $\beta$, Mathlib's instance makes the {term}`sum type` `α ⊕ β` a finite type with `elems := univ.disjSum univ`, where `s.disjSum t := ⟨map inl s.val + map inr t.val, _⟩` for {term}`finite sets <Finite set>` $s$ and $t$ ({term}`multiset operations`). The proof `_` shows that this {term}`multiset <Multiset>` has no duplicates, and the instance's proof of `complete` shows that every `inl a` and every `inr b` is in it.

Sum over a finite set {tags}`math, linear algebra`
: For a {term}`finite set` $s$ of elements of $\iota$ and a function $f : \iota \to \alpha$ to a {term}`commutative ring` $\alpha$, `∑ i ∈ s, f i` (Mathlib's `Finset.sum s f`) is `(map f s.val).sum`, the {term}`multiset sum` of the values ({term}`multiset operations`). For a {term}`finite type` $\iota$, `∑ i, f i` is `∑ i ∈ Finset.univ, f i`, the sum over all of $\iota$. Mathlib asks only that $\alpha$ be an additive commutative monoid.

Sum type {tags}`math, lean-lang, linear algebra`
: For types $\alpha$ and $\beta$, `α ⊕ β` (Lean's `Sum α β`) is the inductive type with the constructors `inl : α → α ⊕ β` and `inr : β → α ⊕ β`. The kernel adds the recursor `Sum.rec`, with `Sum.rec f g (inl a) ≡ f a` and `Sum.rec f g (inr b) ≡ g b`: a copy of $\alpha$ next to a copy of $\beta$. `Sum.elim f g` is `Sum.rec f g` for functions $f : \alpha \to \gamma$ and $g : \beta \to \gamma$, one function on `α ⊕ β`; Mathlib writes it `f ⊕ᵥ g` when $f$ and $g$ are vectors. `Sum.swap := Sum.elim inr inl : α ⊕ β → β ⊕ α` exchanges the two sides.

Topology and limits {tags}`math`
: Mathlib's topology: a `TopologicalSpace α` says which {term}`sets <Set>` are open (`IsOpen`), and from it come closed sets, continuous functions, the neighborhood {term}`filter` `𝓝 x`, limits `Tendsto f l (𝓝 y)` along a filter such as `atTop` on the {term}`natural numbers <Natural number>`, `limsup` along a filter, the order topologies of the {term}`real numbers <Real number>`, the {term}`nonnegative real numbers <Nonnegative real number>` and the {term}`extended nonnegative real numbers <Extended nonnegative real number>`, and infinite sums `∑' i, f i` (`tsum`), the limits of {term}`finite sums <Finite sum>`. These definitions are not expanded on this site.

True {tags}`math, lean-lang, logic`
: The proposition `True` is the inductive type with the single constructor `True.intro : True`, so it always holds.

Unit type {tags}`math, lean-lang`
: The type `Unit` is a structure with no fields, so it has exactly one element, `()`. Lean defines it as `PUnit`, the same type in every universe.

Upper and lower bounds {tags}`math`
: For a {term}`set <Set>` $s$ in a type with an order, `upperBounds s` is the set `ofPred (x ↦ ∀ a ∈ s, a ≤ x)` of the elements above every element of $s$, and `lowerBounds s` is the set of the elements below every element of $s$. $s$ is bounded above, `BddAbove s`, when `upperBounds s` is nonempty, and bounded below, `BddBelow s`, when `lowerBounds s` is. $a$ is a least upper bound of $s$, `IsLUB s a`, when $a \in$ `upperBounds s` and $a \in$ `lowerBounds (upperBounds s)` (a {term}`conjunction`): $a$ is an upper bound and is below every upper bound. Dually, `IsGLB s a` says that $a$ is a greatest lower bound.

Variance {tags}`math, probability theory, kalman filtering`
: For a real random variable $X$ and a {term}`measure` $\mu$, `variance X μ := (evariance X μ).toReal`, written `Var[X; μ]` ({term}`extended variance`, {term}`extended nonnegative real number`). It is $0$ when the extended variance is $\infty$.

Well-Founded {tags}`math, kinesiology, logic`
: (Of a structure) all terms within the structure are either primitive, or {term}`defined <definition>` in terms of primitives (there are no infinitely descending chains of definitions).
:::
