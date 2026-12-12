% Single source of glossary terms; included by sites/<book>/glossary.md
:::{glossary}  
Absolute value
: For {term}`commutative rings <Commutative ring>` $R$ and $S$, with $S$ a {term}`partial order`, a function $f : R \to S$ is an absolute value, `IsAbsoluteValue f`, when for all $x, y : R$: $0 \le f\,x$; $f\,x = 0 \leftrightarrow x = 0$ (using {term}`equality <Equality>` and {term}`logical equivalence`); $f\,(x + y) \le f\,x + f\,y$; and $f\,(x \cdot y) = f\,x \cdot f\,y$. Mathlib asks only that $R$ and $S$ be semirings. This is a class of proofs, so it is a proposition.

Boolean
: The type `Bool` is the inductive type with the two constructors `false` and `true`. The kernel adds the recursor `Bool.rec`, with `Bool.rec f t false ≡ f` and `Bool.rec f t true ≡ t`. Unlike a proposition, a Boolean is data: a program can compute it and branch on it.

Boolean and
: For {term}`Booleans <Boolean>` $a$ and $b$, `a && b` (Lean's `Bool.and`) is defined by recursion on $a$: `false && b := false` and `true && b := b`.

Boolean reflection
: For a {term}`Boolean` $b$ and a proposition $p$, `Bool.Reflects b p` is defined by recursion on $b$: `Bool.Reflects false p := ¬p` and `Bool.Reflects true p := p`, using {term}`negation <Negation>`. It says that $b$ answers the question whether $p$ holds correctly.

Cauchy completion
: The Cauchy completion of $\mathbb Q$, `CauSeq.Completion.Cauchy abs`, is the {term}`quotient <Quotient>` of the {term}`Cauchy sequence type` by the {term}`Cauchy sequence equivalence`. For a sequence $f$, `mk f` is its class `⟦f⟧`, and for a {term}`rational number` $x$, `ofRat x` is `mk (const x)`, using the {term}`Cauchy sequence operations`.

Cauchy completion inverse
: On the {term}`Cauchy completion`, $x^{-1}$ is `Quotient.liftOn x (f ↦ if h : LimZero f then 0 else mk (inv f h))`, using the {term}`quotient <Quotient>`, {term}`if-then-else <If-then-else>`, {term}`limit zero`, the {term}`Cauchy sequence inverse` and the {term}`Cauchy completion operations`. Whether `LimZero f` holds is decided by {term}`classical decidability <Classical decidability>`, so the inverse is `noncomputable`.

Cauchy completion operations
: On the {term}`Cauchy completion`, $0 :=$ `ofRat 0` and $1 :=$ `ofRat 1`. Addition, multiplication and subtraction are `Quotient.map₂` of the {term}`Cauchy sequence operations`, and negation is `Quotient.map` of the negation of sequences ({term}`quotient lifts and maps`), so that `mk f + mk g ≡ mk (f + g)`, and likewise for the others. Also `natCast n := mk n` and `intCast z := mk z`, the classes of the casts of sequences, for a {term}`natural number <Natural number>` $n$ and an {term}`integer <Integer>` $z$, and `ratCast q := ofRat q` for a {term}`rational number` $q$, with the {term}`rational commutative ring`.

Cauchy sequence
: A sequence $f : \mathbb N \to \mathbb Q$ of {term}`rational numbers <Rational number>` is a Cauchy sequence, `IsCauSeq abs f`, when for every $\varepsilon > 0$ there is an index $i$ with $\mathrm{abs}\,(f\,j - f\,i) < \varepsilon$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier>`, with the {term}`natural number order`). Here $\mathrm{abs}$ is the {term}`lattice absolute value`, and the arithmetic and order are those of the {term}`rational field` and the {term}`rational linear order`. Mathlib allows every `abv : β → α` in place of $\mathrm{abs}$, for a field $\alpha$ with a linear order that is a strict ordered ring and a ring $\beta$.

Cauchy sequence equivalence
: The instance `CauSeq.equiv` is the {term}`setoid <Setoid>` on the {term}`Cauchy sequence type` with $f \approx g$ when `LimZero (f − g)`: two sequences are equivalent when their difference has {term}`limit zero`, with the difference from the {term}`Cauchy sequence operations`.

Cauchy sequence inverse
: For an element $f$ of the {term}`Cauchy sequence type` and a proof $h_f$ of $\lnot$`LimZero f` ({term}`negation <Negation>` of {term}`limit zero`), `CauSeq.inv f h_f` is the sequence $n \mapsto (f\,n)^{-1}$, with the inverse from the {term}`rational field`.

Cauchy sequence lattice operations
: On the {term}`Cauchy sequence type`, $(f \sqcup g)\,n := f\,n \sqcup g\,n$ and $(f \sqcap g)\,n := f\,n \sqcap g\,n$, pointwise, where on {term}`rational numbers <Rational number>` $\sqcup$ and $\sqcap$ are $\max$ and $\min$, from the {term}`lattice of a linear order` for the {term}`rational linear order`.

Cauchy sequence operations
: The operations on the {term}`Cauchy sequence type` act pointwise, with the operations of the {term}`rational commutative ring`: $(f + g)\,n := f\,n + g\,n$, $(f \cdot g)\,n := f\,n \cdot g\,n$, $(-f)\,n := -f\,n$, and $f - g := f + -g$. For $x : \mathbb Q$, `const x` is the constant sequence with `const x n := x`. Then $0 :=$ `const 0`, $1 :=$ `const 1`, `natCast n := const (natCast n)` for a {term}`natural number <Natural number>` $n$, and `intCast z := const (intCast z)` for an {term}`integer <Integer>` $z$.

Cauchy sequence order
: An element $f$ of the {term}`Cauchy sequence type` is positive, `Pos f`, when there are $K > 0$ and an index $i$ with $K \le f\,j$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier>`, with the {term}`natural number order` and the {term}`rational linear order`): the sequence is eventually bounded away from zero from above. Then $f < g$ is `Pos (g − f)`, with the difference from the {term}`Cauchy sequence operations`, and $f \le g$ is the {term}`disjunction` $f < g \lor f \approx g$, with the {term}`Cauchy sequence equivalence`.

Cauchy sequence type
: `CauSeq ℚ abs` is the {term}`subtype <Subtype>` `{f : ℕ → ℚ // IsCauSeq abs f}` of the {term}`Cauchy sequences <Cauchy sequence>` of {term}`rational numbers <Rational number>`. We write $f\,n$ for the value at $n$ of the underlying function of an element $f$.

Classical choose
: For a predicate $p$ on a type $\alpha$ and a proof $h$ of the {term}`existential quantifier <Existential quantifier>` $\exists x, p\,x$, `Classical.choose h` is `(Classical.choice _ : {x // p x}).val`. It is the `val` field of the element of the {term}`subtype <Subtype>` that the axiom of choice picks, given a proof `_` that the subtype is a {term}`nonempty type <Nonempty type>`. Its property `Classical.choose_spec h : p (Classical.choose h)` is the `property` field of the same element.

Classical decidability
: For every proposition $p$, `Classical.propDecidable p : Decidable p` is `Classical.choice _`, where the proof `_` that `Decidable p` is a {term}`nonempty type <Nonempty type>` is built by cases on the law of excluded middle, $p \lor \lnot p$: from a proof $h$ of $p$ it is `⟨isTrue h⟩`, and from a proof $h$ of $\lnot p$ it is `⟨isFalse h⟩` ({term}`decisions from proofs <Decision from a proof>`). The command `open scoped Classical` makes it an instance, so that every proposition counts as a {term}`decidable proposition <Decidable proposition>` and {term}`if-then-else <If-then-else>` can branch on it. No program computes it, so Lean marks definitions that use it `noncomputable`.

Commutative ring
: For a type $\alpha$, an instance of the class `CommRing α` provides $0, 1 : \alpha$, the operations $+$, $\cdot$, $-a$ and $a - b$, scalar multiples `nsmul : ℕ → α → α` and `zsmul : ℤ → α → α`, powers `npow : ℕ → α → α`, and casts `natCast : ℕ → α` and `intCast : ℤ → α` from the {term}`natural numbers <Natural number>` and the {term}`integers <Integer>`. Its laws, stated with {term}`equality <Equality>`, are: $+$ is associative and commutative, $0 + a = a + 0 = a$, $-a + a = 0$, and $a - b = a + -b$; $\cdot$ is associative and commutative, $1 \cdot a = a \cdot 1 = a$, $0 \cdot a = a \cdot 0 = 0$, and $\cdot$ distributes over $+$; `nsmul 0 a = 0`, `nsmul (succ n) a = nsmul n a + a`, `zsmul (ofNat n) a = nsmul n a`, and `zsmul (negSucc n) a = −nsmul (succ n) a`; `npow 0 a = 1` and `npow (succ n) a = npow n a · a`; `natCast 0 = 0` and `natCast (succ n) = natCast n + 1`; and `intCast (ofNat n) = natCast n` and `intCast (negSucc n) = −natCast (succ n)`.

Comparison by less and equal
: For a type with $<$ and $=$ both {term}`decidable <Decidable proposition>`, `compareOfLessAndEq x y` is the {term}`ordering <Ordering>` `if x < y then lt else if x = y then eq else gt`, using {term}`if-then-else <If-then-else>`.

Conditionally complete linear order
: For a type $\alpha$, an instance of the class `ConditionallyCompleteLinearOrder α` is a {term}`lattice` with functions `sSup, sInf : Set α → α` on {term}`sets <Set>` and these laws, stated with {term}`upper and lower bounds`: `IsLUB s a → IsLUB s (sSup s)` and `IsGLB s a → IsGLB s (sInf s)`; `s.Nonempty → BddAbove s → ∃ a, IsLUB s a` and `s.Nonempty → BddBelow s → ∃ a, IsGLB s a` (an {term}`existential quantifier <Existential quantifier>`); $a \le b \lor b \le a$ (a {term}`disjunction`); {term}`decisions <Decidable proposition>` of $a \le b$, $a = b$ and $a < b$; `¬BddAbove s → sSup s = sSup ∅` and `¬BddBelow s → sInf s = sInf ∅` (with {term}`negation <Negation>` and {term}`equality <Equality>`); and `compare a b := compareOfLessAndEq a b` ({term}`comparison by less and equal`). So every nonempty set that is bounded above has a least upper bound, `sSup s` is one, and on the other sets `sSup` takes a fixed value. In Mathlib the class is assembled from `ConditionallyCompleteLattice`, `Lattice`, `OrderSupSet`, `OrderInfSet` and `Ord`.

Conjunction
: For propositions $a$ and $b$, the conjunction $a \land b$ (Lean's `And a b`) is the structure with the single constructor `And.intro : a → b → a ∧ b`. Its fields `left : a` and `right : b` are the two proofs.

Coprime
: {term}`Natural numbers <Natural number>` $m$ and $n$ are coprime (Lean's `Nat.Coprime m n`) when their {term}`greatest common divisor` is $\mathrm{succ}\,\mathrm{zero}$, that is, $1$.

Decidable proposition
: For a proposition $p$, the class `Decidable p` is the structure with the fields `decide : Bool` and `reflects_decide : Bool.Reflects decide p`: a {term}`Boolean` together with a proof of the {term}`Boolean reflection` that says it answers $p$ correctly. An instance of `Decidable p` decides $p$, and $p$ is then called decidable.

Decision from a proof
: For a proposition $p$, `isTrue (h : p) : Decidable p` is `⟨true, h⟩`, and `isFalse (h : ¬p) : Decidable p` is `⟨false, h⟩`: a proof of $p$, or of its {term}`negation <Negation>`, decides $p$. The proofs fit because `Bool.Reflects true p` is $p$ and `Bool.Reflects false p` is $\lnot p$, by the definition of {term}`Boolean reflection`.

Definition 
: (Of a term) a set of requirements which are necessary and sufficient to be in the category labeled by the term.  

Disjunction
: For propositions $a$ and $b$, the disjunction $a \lor b$ (Lean's `Or a b`) is the inductive type with the constructors `Or.inl : a → a ∨ b` and `Or.inr : b → a ∨ b`. Its recursor is proof by cases: for every proposition $c$, if $a \to c$ and $b \to c$, then $a \lor b \to c$.

Equality
: For a type $\alpha$ and $a, b : \alpha$, the proposition $a = b$ (Lean's `Eq a b`) is the inductive type with the single constructor `Eq.refl a : a = a`. The kernel adds the recursor `Eq.rec`, which turns an element $c$ of $C\,a$ and a proof of $a = b$ into an element of $C\,b$, for every type $C\,x$ given for each $x : \alpha$, with the computation rule `Eq.rec c (Eq.refl a) ≡ c`.

Existential quantifier
: For a predicate $p : \alpha \to \mathrm{Prop}$, the proposition $\exists x, p\,x$ (Lean's `Exists p`) is the inductive type with the single constructor `Exists.intro (w : α) : p w → ∃ x, p x`. Its recursor proves a proposition $c$ from $\exists x, p\,x$, given a proof of $c$ from every $w$ with $p\,w$. Because $\exists x, p\,x$ is a proposition, its recursor only produces proofs: it never hands out the witness $w$ as data.

False
: The proposition `False` is the inductive type with no constructors, so it has no proof. The kernel adds the recursor `False.rec : False → C`, for every type $C$: a proof of `False` gives an element of every type.

Field
: For a type $K$, an instance of the class `Field K` is a {term}`commutative ring` together with an inverse $a^{-1}$, a division $a / b$, integer powers `zpow : ℤ → K → K`, casts `ratCast : ℚ → K` and `nnratCast : ℚ≥0 → K` from the {term}`rational numbers <Rational number>` and the {term}`nonnegative rationals <Nonnegative rational>`, and scalar multiples `qsmul : ℚ → K → K` and `nnqsmul : ℚ≥0 → K → K`. Its laws are: $a / b = a \cdot b^{-1}$; $a \ne 0 \to a \cdot a^{-1} = 1$ (using {term}`negation <Negation>` and {term}`equality <Equality>`); $0^{-1} = 0$; $\exists\,a\,b, a \ne b$ (an {term}`existential quantifier <Existential quantifier>`); `zpow (ofNat zero) a = 1`, `zpow (ofNat (succ n)) a = zpow (ofNat n) a · a`, and `zpow (negSucc n) a = (zpow (ofNat (succ n)) a)⁻¹`; `ratCast q = intCast q.num / natCast q.den`; `nnratCast q = natCast (natAbs q.val.num) / natCast q.val.den`, with the {term}`absolute value <Integer absolute value>`; and `qsmul q a = ratCast q · a` and `nnqsmul q a = nnratCast q · a`. In Mathlib a field is a commutative ring that is a division ring, and the class is assembled from `DivInvMonoid`, `Nontrivial`, `NNRatCast` and `RatCast`.

Greatest common divisor
: For {term}`natural numbers <Natural number>` $m$ and $n$, `Nat.gcd m n`, written $\gcd\,m\,n$, is `if m = zero then n else gcd (n % m) m`, using {term}`if-then-else <If-then-else>` and the {term}`remainder <Natural number remainder>`. It is defined by structural recursion on a bound for $m$ (Lean's `WellFounded.Nat.fix`), as the remainder is.

If-then-else
: For a {term}`decidable proposition <Decidable proposition>` $c$ and functions $t : c \to \alpha$ and $e : \lnot c \to \alpha$, `dite c t e`, written `if h : c then t h else e h`, is defined by `Bool.rec` on `decide c`, applied to `reflects_decide`. When `decide c` is `true`, `reflects_decide` is a proof of $c$, by the definition of {term}`Boolean reflection`, and it is passed to $t$. When `decide c` is `false`, it is a proof of $\lnot c$, and it is passed to $e$. For $a, b : \alpha$, `if c then a else b` is `dite c (fun _ ↦ a) (fun _ ↦ b)`.

Integer
: The type `Int`, written $\mathbb Z$, is the inductive type with the constructors `ofNat : ℕ → ℤ` and `negSucc : ℕ → ℤ`. `ofNat n` is the {term}`natural number <Natural number>` $n$ as an integer, and `negSucc n` stands for $-(n + 1)$. The kernel adds the recursor `Int.rec`, with `Int.rec f g (ofNat n) ≡ f n` and `Int.rec f g (negSucc n) ≡ g n`.

Integer absolute value
: For an {term}`integer <Integer>` $a$, the {term}`natural number <Natural number>` `Int.natAbs a` is defined by cases on $a$: `natAbs (ofNat m) := m` and `natAbs (negSucc m) := succ m`.

Integer addition
: For {term}`integers <Integer>` $a$ and $b$, $a + b$ (Lean's `Int.add`) is defined by cases on both, using {term}`natural number addition` and the {term}`difference of naturals <Integer difference of naturals>`: `ofNat m + ofNat n := ofNat (m + n)`, `ofNat m + negSucc n := subNatNat m (succ n)`, `negSucc m + ofNat n := subNatNat n (succ m)`, and `negSucc m + negSucc n := negSucc (succ (m + n))`.

Integer decidable equality
: `Int.decEq a b` decides the {term}`equality <Equality>` $a = b$ of {term}`integers <Integer>` by cases: for `ofNat m` and `ofNat n`, and for `negSucc m` and `negSucc n`, it is `isTrue _` or `isFalse _` according to the {term}`natural number decidable equality` `Nat.decEq m n`, and for `ofNat` and `negSucc` in either order it is `isFalse _`. These are {term}`decisions from proofs <Decision from a proof>`, which make $a = b$ a {term}`decidable proposition <Decidable proposition>`.

Integer decidable order
: `Int.decNonneg` decides {term}`nonnegativity <Integer nonnegativity>` by cases: on `ofNat n` it is `isTrue (NonNeg.mk n)`, and on `negSucc n` it is `isFalse _`, a {term}`decision from a proof <Decision from a proof>`. `Int.decLe a b` is `decNonneg (b − a)`, which decides the {term}`integer order` $a \le b$, and `Int.decLt a b` is `decNonneg (b − (a + 1))`, which decides the {term}`integer strict order` $a < b$. Both make the comparison a {term}`decidable proposition <Decidable proposition>`, using {term}`integer subtraction`, {term}`integer addition` and the {term}`integer one <Integer zero and one>`.

Integer difference of naturals
: For {term}`natural numbers <Natural number>` $m$ and $n$, the {term}`integer <Integer>` `Int.subNatNat m n`, which stands for $m - n$, is defined by cases on the truncated {term}`difference <Natural number subtraction>` $n - m$: if $n - m = \mathrm{zero}$, it is `ofNat (m − n)`, and if $n - m = \mathrm{succ}\,k$, it is `negSucc k`.

Integer divisibility
: For {term}`integers <Integer>` $a$ and $b$, $a \mid b$ is the {term}`existential quantifier <Existential quantifier>` $\exists c, b = a \cdot c$, using {term}`integer multiplication`.

Integer division
: For {term}`integers <Integer>` $a$ and $b$, $a / b$ (Lean's `Int.ediv`) is defined by cases on both, using {term}`natural number division`, {term}`integer negation` and the {term}`integer zero <Integer zero and one>`: `ofNat m / ofNat n := ofNat (m / n)`, `ofNat m / negSucc n := −ofNat (m / succ n)`, `negSucc m / ofNat zero := 0`, `negSucc m / ofNat (succ n) := negSucc (m / succ n)`, and `negSucc m / negSucc n := ofNat (succ (m / succ n))`. So $a / 0 = 0$, and for $b > 0$ the quotient rounds down, so that $-1 / 2 = -1$.

Integer multiplication
: For {term}`integers <Integer>` $a$ and $b$, $a \cdot b$ (Lean's `Int.mul`) is defined by cases on both, using {term}`natural number multiplication` and the {term}`negation of a natural number`: `ofNat m · ofNat n := ofNat (m · n)`, `ofNat m · negSucc n := negOfNat (m · succ n)`, `negSucc m · ofNat n := negOfNat (succ m · n)`, and `negSucc m · negSucc n := ofNat (succ m · succ n)`.

Integer negation
: For an {term}`integer <Integer>` $a$, $-a$ (Lean's `Int.neg`) is defined by cases on $a$: $-(\mathtt{ofNat}\,n) :=$ `negOfNat n`, the {term}`negation of the natural number <Negation of a natural number>` $n$, and $-(\mathtt{negSucc}\,n) := \mathtt{ofNat}\,(\mathrm{succ}\,n)$.

Integer nonnegativity
: `Int.NonNeg` is the inductive predicate on {term}`integers <Integer>` with the single constructor `NonNeg.mk (n : ℕ) : NonNeg (ofNat n)`: the integers of the form `ofNat n` are nonnegative. The kernel adds the recursor `NonNeg.rec`.

Integer order
: For {term}`integers <Integer>` $a$ and $b$, $a \le b$ (Lean's `Int.le`) is `NonNeg (b − a)`, using {term}`nonnegativity <Integer nonnegativity>` and {term}`integer subtraction`.

Integer power
: For an {term}`integer <Integer>` $a$ and a {term}`natural number <Natural number>` $n$, $a^n$ (Lean's `Int.pow`) is defined by cases on $a$, using the {term}`natural number power`: $(\mathtt{ofNat}\,m)^n := \mathtt{ofNat}\,(m^n)$, and $(\mathtt{negSucc}\,a')^n$ is `ofNat (natAbs (negSucc a') ^ n)` if $n \% 2 = \mathrm{zero}$, and its {term}`negation <Integer negation>` otherwise. The condition uses the {term}`remainder <Natural number remainder>`, {term}`if-then-else <If-then-else>` decided by {term}`natural number decidable equality`, and the {term}`absolute value <Integer absolute value>`.

Integer strict order
: For {term}`integers <Integer>` $a$ and $b$, $a < b$ (Lean's `Int.lt`) is $a + 1 \le b$, using {term}`integer addition`, the {term}`integer one <Integer zero and one>` and the {term}`integer order`.

Integer subtraction
: For {term}`integers <Integer>` $a$ and $b$, $a - b$ (Lean's `Int.sub`) is $a + -b$, using {term}`integer addition` and {term}`integer negation`.

Integer zero and one
: The {term}`integers <Integer>` $0$ and $1$ are `ofNat zero` and `ofNat (succ zero)`.

Lattice
: For a type $\alpha$, an instance of the class `Lattice α` is a {term}`partial order` with operations $\sqcup$ (join) and $\sqcap$ (meet) such that $a \sqcup b$ is the least element above $a$ and $b$, and $a \sqcap b$ is the greatest element below both: $a \le a \sqcup b$, $b \le a \sqcup b$, and $a \le c \to b \le c \to a \sqcup b \le c$; $a \sqcap b \le a$, $a \sqcap b \le b$, and $a \le b \to a \le c \to a \le b \sqcap c$. A `DistribLattice` also has $(a \sqcup b) \sqcap (a \sqcup c) \le a \sqcup (b \sqcap c)$.

Lattice absolute value
: For a {term}`lattice` with negation, Mathlib defines $\mathrm{abs}\,a := a \sqcup -a$. On the {term}`rational numbers <Rational number>` the lattice is the {term}`lattice of a linear order` for the {term}`rational linear order`, so $a \sqcup b = \max a\,b$, which is `if a ≤ b then b else a`, and $\mathrm{abs}\,a = \max a\,(-a)$, with {term}`rational negation` from the {term}`rational commutative ring`.

Lattice of a linear order
: The instance `LinearOrder.toLattice` makes every {term}`linear order` a {term}`lattice`, with $a \sqcup b := \max a\,b$ and $a \sqcap b := \min a\,b$.

Limit zero
: An element $f$ of the {term}`Cauchy sequence type` tends to zero, `LimZero f`, when for every $\varepsilon > 0$ there is an index $i$ with $\mathrm{abs}\,(f\,j) < \varepsilon$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier>`, with the {term}`natural number order`, the {term}`lattice absolute value` and the {term}`rational linear order`).

Linear order
: For a type $\alpha$, an instance of the class `LinearOrder α` provides relations $\le$ and $<$ on $\alpha$ with these laws: $a \le a$; $a \le b \to b \le c \to a \le c$; $a \le b \to b \le a \to a = b$; $a < b \leftrightarrow a \le b \land \lnot(b \le a)$; and $a \le b \lor b \le a$ (using {term}`equality <Equality>`, {term}`logical equivalence`, {term}`conjunction`, {term}`negation <Negation>` and {term}`disjunction`). It also provides {term}`decisions <Decidable proposition>` of $a \le b$, $a < b$ and $a = b$, and the functions $\min a\,b :=$ `if a ≤ b then a else b`, $\max a\,b :=$ `if a ≤ b then b else a` (an {term}`if-then-else <If-then-else>`), and `compare a b := compareOfLessAndEq a b` ({term}`comparison by less and equal`).

Linear order of a lattice
: `Lattice.toLinearOrder α` makes a {term}`lattice` $\alpha$ a {term}`linear order`, given that $a \le b \lor b \le a$ for all $a$ and $b$ (a {term}`disjunction`), and given {term}`decisions <Decidable proposition>` of $a = b$, $a \le b$ and $a < b$. Its $\max$ is $\sqcup$ and its $\min$ is $\sqcap$.

Logical equivalence
: For propositions $a$ and $b$, $a \leftrightarrow b$ (Lean's `Iff a b`) is the structure with the single constructor `Iff.intro : (a → b) → (b → a) → (a ↔ b)`. Its fields `mp : a → b` and `mpr : b → a` are the two directions.

Natural number
: The type `Nat`, written $\mathbb N$, is the inductive type with the constructors `zero : ℕ` and `succ : ℕ → ℕ`. The kernel adds the recursor `Nat.rec`: for a type $C\,n$ given for each $n : \mathbb N$, from $z : C\,\mathrm{zero}$ and $s : (n : \mathbb N) \to C\,n \to C\,(\mathrm{succ}\,n)$ it gives `Nat.rec z s : (n : ℕ) → C n`, with `Nat.rec z s zero ≡ z` and `Nat.rec z s (succ n) ≡ s n (Nat.rec z s n)`. The numerals $0, 1, 2, \ldots$ stand for `zero`, `succ zero`, `succ (succ zero)`, ….

Natural number addition
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m + n$ (Lean's `Nat.add`) is defined by recursion on $n$: $m + \mathrm{zero} := m$ and $m + \mathrm{succ}\,n := \mathrm{succ}\,(m + n)$.

Natural number Boolean equality
: For {term}`natural numbers <Natural number>` $m$ and $n$, the {term}`Boolean` `Nat.beq m n` is defined by recursion: it is `true` for zero and zero, it is `Nat.beq m n` for $\mathrm{succ}\,m$ and $\mathrm{succ}\,n$, and it is `false` when exactly one of the two is zero.

Natural number Boolean order
: For {term}`natural numbers <Natural number>` $m$ and $n$, the {term}`Boolean` `Nat.ble m n` is defined by recursion: it is `true` for zero and every $n$, `false` for $\mathrm{succ}\,m$ and zero, and `Nat.ble m n` for $\mathrm{succ}\,m$ and $\mathrm{succ}\,n$.

Natural number decidable equality
: For {term}`natural numbers <Natural number>` $m$ and $n$, `Nat.decEq m n : Decidable (m = n)` is `⟨Nat.beq m n, _⟩`, which decides the {term}`equality <Equality>` $m = n$ with the {term}`Boolean equality <Natural number Boolean equality>`. The proof `_` is a proof of the {term}`Boolean reflection` `Bool.Reflects (Nat.beq m n) (m = n)`, which makes $m = n$ a {term}`decidable proposition <Decidable proposition>`.

Natural number decidable order
: For {term}`natural numbers <Natural number>` $m$ and $n$, `Nat.decLe m n : Decidable (m ≤ n)` is `⟨Nat.ble m n, _⟩`, which decides the {term}`order <Natural number order>` $m \le n$ with the {term}`Boolean order <Natural number Boolean order>`, where `_` is a proof of `Bool.Reflects (Nat.ble m n) (m ≤ n)`. `Nat.decLt m n` is `Nat.decLe (succ m) n`, which decides the {term}`strict order <Natural number strict order>` $m < n$. Both make the comparison a {term}`decidable proposition <Decidable proposition>`.

Natural number divisibility
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m \mid n$ ("$m$ divides $n$") is the {term}`existential quantifier <Existential quantifier>` $\exists c, n = m \cdot c$, using {term}`multiplication <Natural number multiplication>`.

Natural number division
: For {term}`natural numbers <Natural number>` $x$ and $y$, $x / y$ (Lean's `Nat.div`) is `if 0 < y then Nat.div.go y x else zero`, using {term}`if-then-else <If-then-else>` and the {term}`strict order <Natural number strict order>`. Here `Nat.div.go y x` counts how many times $y$ can be subtracted from $x$ while $y \le x$, by structural recursion on a bound for $x$, as for the {term}`remainder <Natural number remainder>`. So $x / 0 = 0$: division by zero is defined, and gives zero.

Natural number multiplication
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m \cdot n$ (Lean's `Nat.mul`) is defined by recursion on $n$: $m \cdot \mathrm{zero} := \mathrm{zero}$ and $m \cdot \mathrm{succ}\,n := m \cdot n + m$, using {term}`addition <Natural number addition>`.

Natural number order
: For {term}`natural numbers <Natural number>` $n$ and $m$, $n \le m$ (Lean's `Nat.le n m`) is the inductive proposition with the constructors `Nat.le.refl : n ≤ n` and `Nat.le.step : n ≤ m → n ≤ succ m`: $n \le m$ when $m$ is reached from $n$ by finitely many steps of `succ`. The kernel adds the recursor `Nat.le.rec`, which proves a property of every $m$ with $n \le m$ from the property of $n$ and a step from $m$ to $\mathrm{succ}\,m$. $m \ge n$ means $n \le m$.

Natural number power
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m^n$ (Lean's `Nat.pow`) is defined by recursion on $n$: $m^{\mathrm{zero}} := \mathrm{succ}\,\mathrm{zero}$ and $m^{\mathrm{succ}\,n} := m^n \cdot m$, using {term}`multiplication <Natural number multiplication>`.

Natural number remainder
: For {term}`natural numbers <Natural number>` $n$ and $m$, $n \% m$ (Lean's `Nat.mod`) is defined by $\mathrm{zero} \% m := \mathrm{zero}$ and $\mathrm{succ}\,k \% m :=$ `if m ≤ succ k then Nat.modCore (succ k) m else succ k`, using {term}`if-then-else <If-then-else>` and the {term}`order <Natural number order>` on $\mathbb N$. Here `Nat.modCore x y` subtracts $y$ from $x$, with truncated {term}`subtraction <Natural number subtraction>`, as long as $0 < y \le x$, and returns what is left. It is defined by structural recursion on a bound for $x$: an extra argument, a natural number above $x$, that decreases by one at each step. For $m = 0$ nothing is subtracted, so $n \% 0 = n$.

Natural number strict order
: For {term}`natural numbers <Natural number>` $n$ and $m$, $n < m$ (Lean's `Nat.lt`) is $\mathrm{succ}\,n \le m$, using the {term}`order <Natural number order>` on $\mathbb N$. $m > n$ means $n < m$.

Natural number subtraction
: For {term}`natural numbers <Natural number>` $m$ and $n$, $m - n$ (Lean's `Nat.sub`) is defined by recursion on $n$: $m - \mathrm{zero} := m$ and $m - \mathrm{succ}\,n := \mathrm{pred}\,(m - n)$, using the {term}`predecessor <Predecessor>`. The subtraction is truncated: since $\mathrm{pred}\,\mathrm{zero} = \mathrm{zero}$, $m - n = \mathrm{zero}$ whenever $n \ge m$, so that $3 - 5 = 0$.

Negation
: For a proposition $a$, the negation $\lnot a$ is $a \to$ {term}`False`: a proof of $\lnot a$ turns every proof of $a$ into a proof of `False`. For $a, b : \alpha$, $a \ne b$ is $\lnot(a = b)$, the negation of an {term}`equality <Equality>`.

Negation of a natural number
: For a {term}`natural number <Natural number>` $n$, the {term}`integer <Integer>` `Int.negOfNat n`, which stands for $-n$, is defined by recursion on $n$: `negOfNat zero := 0` and `negOfNat (succ m) := negSucc m`, using the {term}`integer zero <Integer zero and one>`.

Nonempty type
: For a type $\alpha$, `Nonempty α` is the inductive proposition with the single constructor `Nonempty.intro (val : α) : Nonempty α`. It says that $\alpha$ has an element without providing one: like every proposition, its recursor only produces proofs.

Nonnegative rational
: The type `NNRat`, written $\mathbb Q_{\ge 0}$, is the {term}`subtype <Subtype>` `{q : ℚ // 0 ≤ q}` of {term}`rational numbers <Rational number>` that are at least the {term}`rational zero <Rational numerals>` in the {term}`rational order`.

Ordering
: The type `Ordering` is the inductive type with the three constructors `lt`, `eq` and `gt`, the possible results of comparing two elements.

Partial order
: For a type $\alpha$, an instance of the class `PartialOrder α` provides relations $\le$ and $<$ on $\alpha$ with these laws: $a \le a$; $a \le b \to b \le c \to a \le c$; $a < b \leftrightarrow a \le b \land \lnot(b \le a)$; and $a \le b \to b \le a \to a = b$ (using {term}`equality <Equality>`, {term}`logical equivalence`, {term}`conjunction` and {term}`negation <Negation>`). Unlike a {term}`linear order`, it need not have $a \le b \lor b \le a$.

Predecessor
: For a {term}`natural number <Natural number>` $n$, `Nat.pred n` is defined by recursion on $n$: $\mathrm{pred}\,\mathrm{zero} := \mathrm{zero}$ and $\mathrm{pred}\,(\mathrm{succ}\,n) := n$.

Quotient
: For a {term}`setoid <Setoid>` $s$ on a type $\alpha$, the quotient type `Quotient s` is `Quot s.r`, the kernel's quotient of $\alpha$ by the relation of $s$. The element of `Quotient s` that $a : \alpha$ maps to is written `⟦a⟧` and is `Quot.mk s.r a`. A function $f : \alpha \to \beta$ with $f\,a = f\,b$ whenever $a \approx b$ passes to `Quotient.lift f h : Quotient s → β`, which is `Quot.lift f h`, where $h$ is a proof of that condition. `Quotient.liftOn q f h` is `Quotient.lift f h q`, the same function with its argument first. `Quotient.ind` is `Quot.ind`: a property of the elements of `Quotient s` that holds of `⟦a⟧` for every $a : \alpha$ holds of every element.

Quotient lifts and maps
: For {term}`setoids <Setoid>` on types $\alpha$ and $\alpha'$, a function $f : \alpha \to \alpha' \to \beta$, and a proof $h$ that $a_1 \approx b_1$ and $a_2 \approx b_2$ imply $f\,a_1\,a_2 = f\,b_1\,b_2$, the two-argument lift `Quotient.lift₂ f h q₁ q₂` is `Quotient.lift (fun a ↦ Quotient.lift (f a) _ q₂) _ q₁`, where the two proofs `_` are built from $h$, and `Quotient.liftOn₂ q₁ q₂ f h` is `Quotient.lift₂ f h q₁ q₂`. For a function $f : \alpha \to \beta$ between types with setoids and a proof $h$ that $a \approx b$ implies $f\,a \approx f\,b$, `Quotient.map f h` is `Quotient.lift (fun a ↦ ⟦f a⟧) _`, a function between the {term}`quotients <Quotient>`. `Quotient.map₂ f h` is `Quotient.lift₂ (fun a b ↦ ⟦f a b⟧) _`, for a function of two arguments. By the kernel's computation rule, `Quotient.liftOn₂ ⟦a⟧ ⟦b⟧ f h ≡ f a b`, `Quotient.map f h ⟦a⟧ ≡ ⟦f a⟧` and `Quotient.map₂ f h ⟦a⟧ ⟦b⟧ ≡ ⟦f a b⟧`. `Quotient.map` and `Quotient.map₂` are Mathlib's, and the rest is Lean core's.

Rational addition
: For {term}`rational numbers <Rational number>` $a$ and $b$, let $g := \gcd\,a.\mathrm{den}\,b.\mathrm{den}$ (the {term}`greatest common divisor`). If $g = 1$, then $a + b$ (Lean's `Rat.add`) is $\langle a.\mathrm{num} \cdot b.\mathrm{den} + b.\mathrm{num} \cdot a.\mathrm{den},\ a.\mathrm{den} \cdot b.\mathrm{den}\rangle$. Otherwise it is `maybeNormalize N ((a.den / g) · b.den) g₁` ({term}`normalization <Rational normalization>`), where $N := a.\mathrm{num} \cdot (b.\mathrm{den}/g) + b.\mathrm{num} \cdot (a.\mathrm{den}/g)$ and $g_1 := \gcd\,(\mathtt{natAbs}\,N)\,g$. The denominators are cast to integers with `ofNat` in the numerators. The operations are {term}`integer addition`, {term}`integer multiplication`, {term}`natural number multiplication` and {term}`natural number division`, and the case split is an {term}`if-then-else <If-then-else>`.

Rational Boolean order
: For {term}`rational numbers <Rational number>` $a$ and $b$, the {term}`Boolean` `Rat.blt a b` decides $a < b$ by the signs of the numerators where it can: it is `true` if $a.\mathrm{num} < 0 \le b.\mathrm{num}$; otherwise, if $a.\mathrm{num} = 0$, it is `decide (0 < b.num)`; otherwise it is `false` if $0 < a.\mathrm{num}$ and $b.\mathrm{num} \le 0$; and otherwise it is `decide (a.num · ofNat b.den < b.num · ofNat a.den)`. The conditions are {term}`decidable propositions <Decidable proposition>` from the {term}`integer decidable order` and {term}`integer decidable equality`, combined with {term}`Boolean and`, and the cases are an {term}`if-then-else <If-then-else>`.

Rational commutative ring
: The instance `Rat.commRing` of the {term}`commutative ring` class on the {term}`rational numbers <Rational number>` takes $0$, $1$ ({term}`rational numerals`), $+$ ({term}`rational addition`), $\cdot$ ({term}`rational multiplication`), $-a$ ({term}`rational negation`) and $a - b$ ({term}`rational subtraction`) from `Rat`. It sets `nsmul n q := natCast n · q`, `zsmul z q := ofInt z · q`, `npow n q := q ^ n` (the {term}`rational power`), `natCast n := ofInt (ofNat n)` and `intCast := Rat.ofInt`. In Mathlib it is assembled from `Rat.addCommGroup` and `Rat.commMonoid`.

Rational decidable order
: `Rat.instDecidableLe a b` and `Rat.instDecidableLt a b` decide the {term}`rational order` $a \le b$ and $a < b$ by deciding the {term}`equality <Equality>` of the {term}`Booleans <Boolean>` that define them. Equality of {term}`rational numbers <Rational number>` is decided by {term}`integer decidable equality` on the numerators, then {term}`natural number decidable equality` on the denominators, with an {term}`if-then-else <If-then-else>`. All three make the comparison a {term}`decidable proposition <Decidable proposition>`.

Rational division
: For {term}`rational numbers <Rational number>` $a$ and $b$, $a / b$ (Lean's `Rat.div`) is $a \cdot b^{-1}$, using {term}`rational multiplication` and the {term}`rational inverse`. So $a / 0 = a \cdot 0 = 0$.

Rational field
: The instance `Rat.instField` of the {term}`field` class on the {term}`rational numbers <Rational number>` extends the {term}`rational commutative ring` with $a^{-1}$ := `Rat.inv` (the {term}`rational inverse`), $a / b$ := `Rat.div` ({term}`rational division`), `zpow z q := Rat.zpow q z` (the {term}`rational power`), `ratCast q := q`, `nnratCast q := q.val` for a {term}`nonnegative rational`, `qsmul q a := q · a` and `nnqsmul q a := q.val · a`, with {term}`rational multiplication`. In Mathlib it is assembled from `Rat.commRing` and `Rat.commGroupWithZero`.

Rational inverse
: For a {term}`rational number` $a$, $a^{-1}$ (Lean's `Rat.inv`) is $\langle -\mathtt{ofNat}\,a.\mathrm{den},\ \mathtt{natAbs}\,a.\mathrm{num}\rangle$ if $a.\mathrm{num} < 0$, $\langle \mathtt{ofNat}\,a.\mathrm{den},\ \mathtt{natAbs}\,a.\mathrm{num}\rangle$ if $0 < a.\mathrm{num}$, and $a$ otherwise, using {term}`if-then-else <If-then-else>` decided by the {term}`integer decidable order`. So $0^{-1} = 0$: the inverse of zero is defined, and is zero.

Rational linear order
: The instance `Rat.linearOrder` of the {term}`linear order` class on the {term}`rational numbers <Rational number>` takes $\le$ and $<$ from the {term}`rational order`, decides them and equality by the {term}`rational decidable order`, and uses the class's own definitions of $\min$, $\max$ and `compare`.

Rational multiplication
: For {term}`rational numbers <Rational number>` $a$ and $b$, let $g_1 := \gcd\,(\mathtt{natAbs}\,a.\mathrm{num})\,b.\mathrm{den}$ and $g_2 := \gcd\,(\mathtt{natAbs}\,b.\mathrm{num})\,a.\mathrm{den}$ (the {term}`greatest common divisor`). Then $a \cdot b$ (Lean's `Rat.mul`) is $\langle (a.\mathrm{num} / g_1) \cdot (b.\mathrm{num} / g_2),\ (a.\mathrm{den} / g_2) \cdot (b.\mathrm{den} / g_1)\rangle$, using {term}`integer division`, {term}`integer multiplication`, {term}`natural number division` and {term}`natural number multiplication`.

Rational negation
: For a {term}`rational number` $a$, $-a$ (Lean's `Rat.neg`) is $\langle -a.\mathrm{num},\ a.\mathrm{den}\rangle$, using {term}`integer negation`.

Rational normalization
: For an {term}`integer <Integer>` $n$ and {term}`natural numbers <Natural number>` $d$ and $g$, where $g$ divides $n$ and $d$, `Rat.maybeNormalize n d g` is $\langle n, d\rangle$ if $g = 1$, and $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$ otherwise, using {term}`if-then-else <If-then-else>`, {term}`integer division` and {term}`natural number division`. It also takes proofs that the result is a valid {term}`rational number`. For $d \ne \mathrm{zero}$, `Rat.normalize n d` is `maybeNormalize n d (gcd (natAbs n) d)`, which divides $n$ and $d$ by their {term}`greatest common divisor`: the fraction $n/d$ in lowest terms.

Rational number
: The type `Rat`, written $\mathbb Q$, is the structure with four fields: a numerator `num : ℤ`, a denominator `den : ℕ`, a proof `den_nz : den ≠ zero`, and a proof `reduced : Nat.Coprime (natAbs num) den`. So a rational number is a fraction $\mathrm{num}/\mathrm{den}$ in lowest terms with a positive denominator, built from an {term}`integer <Integer>`, a {term}`natural number <Natural number>`, {term}`negation <Negation>`, {term}`equality <Equality>`, the {term}`absolute value <Integer absolute value>` and {term}`coprimality <Coprime>`. We write $\langle n, d\rangle$ for the rational with numerator $n$ and denominator $d$, leaving out the proofs. The kernel adds the recursor `Rat.rec`, with `Rat.rec f ⟨n, d, h, c⟩ ≡ f n d h c`.

Rational numerals
: For an {term}`integer <Integer>` $z$, `Rat.ofInt z` is the {term}`rational number` $\langle z, 1\rangle$. For a {term}`natural number <Natural number>` $n$, `natCast n` is `ofInt (ofNat n)`. The rationals $0$ and $1$ are `natCast zero` and `natCast (succ zero)`.

Rational order
: For {term}`rational numbers <Rational number>` $a$ and $b$, $a \le b$ is `Rat.blt b a = false` and $a < b$ is `Rat.blt a b = true`, using the {term}`rational Boolean order`.

Rational power
: For a {term}`rational number` $q$ and a {term}`natural number <Natural number>` $n$, $q^n$ (Lean's `Rat.pow`) is $\langle q.\mathrm{num}^n,\ q.\mathrm{den}^n\rangle$, using the {term}`integer power` and the {term}`natural number power`. For an {term}`integer <Integer>` exponent, `Rat.zpow q (ofNat n)` is $q^n$ and `Rat.zpow q (negSucc n)` is $(q^{\mathrm{succ}\,n})^{-1}$, using the {term}`rational inverse`.

Rational subtraction
: For {term}`rational numbers <Rational number>` $a$ and $b$, $a - b$ (Lean's `Rat.sub`) is computed as in {term}`rational addition`, with {term}`integer subtraction` in place of addition in the numerator: with $g = 1$ it is $\langle a.\mathrm{num} \cdot b.\mathrm{den} - b.\mathrm{num} \cdot a.\mathrm{den},\ a.\mathrm{den} \cdot b.\mathrm{den}\rangle$.

Real arithmetic
: The operations on {term}`real numbers <Real number>` are those of the {term}`Cauchy completion operations`, wrapped by the constructor: $0 := \langle 0\rangle$, $1 := \langle 1\rangle$, $\langle a\rangle + \langle b\rangle := \langle a + b\rangle$, $-\langle a\rangle := \langle -a\rangle$, $\langle a\rangle \cdot \langle b\rangle := \langle a \cdot b\rangle$ and $a - b := a + -b$. The casts are `natCast n := ⟨n⟩`, `intCast z := ⟨z⟩`, `ratCast q := ⟨q⟩` and `nnratCast q := ⟨q⟩`, from the casts of the completion, for a {term}`natural number <Natural number>` $n$, an {term}`integer <Integer>` $z$, a {term}`rational number` $q$ and a {term}`nonnegative rational` $q$. Mathlib makes these definitions private, so that they are used only through the instances.

Real commutative ring
: The instance `Real.commRing` of the {term}`commutative ring` class on the {term}`real numbers <Real number>` takes $0$, $1$, $+$, $\cdot$, $-a$, $a - b$, `natCast` and `intCast` from the {term}`real arithmetic`. It sets `npow := npowRec`, `nsmul := nsmulRec` and `zsmul := zsmulRec`, defined by recursion on the {term}`natural number <Natural number>`: `npowRec zero a := 1` and `npowRec (succ n) a := npowRec n a · a`, and likewise for the others, with $0$ and $+$ for `nsmulRec`, and with negation for the `negSucc` case of `zsmulRec`, as in the {term}`integer <Integer>` laws of a commutative ring.

Real conditionally complete linear order
: The instance of the {term}`conditionally complete linear order` class on the {term}`real numbers <Real number>` is built from the {term}`real linear order` and the {term}`real lattice`, with `sSup` and `sInf` from the {term}`real supremum and infimum`.

Real field
: The instance `Real.instField` of the {term}`field` class on the {term}`real numbers <Real number>` extends the {term}`real commutative ring` with $a^{-1}$ := `Real.inv′` (the {term}`real inverse`), $a / b := a \cdot b^{-1}$, the default `zpow` of `DivInvMonoid` (powers $a^n$ for `ofNat n`, and $(a^{\mathrm{succ}\,n})^{-1}$ for `negSucc n`), `ratCast q := ⟨q⟩` and `nnratCast q := ⟨q⟩` from the {term}`real arithmetic`, `qsmul q a := ratCast q · a`, and `nnqsmul q a := nnratCast q · a`, for a {term}`rational number` or a {term}`nonnegative rational` $q$.

Real from a Cauchy sequence
: For an element $f$ of the {term}`Cauchy sequence type`, `Real.mk f` is the {term}`real number` $\langle \mathtt{mk}\,f\rangle$, where `mk f` is the class of $f$ in the {term}`Cauchy completion`.

Real inverse
: For a {term}`real number` $\langle a\rangle$, `Real.inv′ ⟨a⟩` is $\langle a^{-1}\rangle$, with the {term}`Cauchy completion inverse`. Like that inverse, it is `noncomputable`.

Real lattice
: The instance `Real.lattice` of the `DistribLattice` class, a {term}`lattice` with the distributive law, on the {term}`real numbers <Real number>` takes $\sqcup$ and $\sqcap$ from the {term}`real lattice operations`, and its order from the {term}`real partial order`.

Real lattice operations
: On {term}`real numbers <Real number>`, $\langle ⟦f⟧\rangle \sqcup \langle ⟦g⟧\rangle := \langle ⟦f \sqcup g⟧\rangle$ and $\langle ⟦f⟧\rangle \sqcap \langle ⟦g⟧\rangle := \langle ⟦f \sqcap g⟧\rangle$, defined with `Quotient.map₂` ({term}`quotient lifts and maps`) from the {term}`Cauchy sequence lattice operations` on the {term}`Cauchy completion`. Like the {term}`real arithmetic`, they are private.

Real linear order
: The instance `Real.linearOrder` of the {term}`linear order` class on the {term}`real numbers <Real number>` is `Lattice.toLinearOrder ℝ`, the {term}`linear order of a lattice` for the {term}`real lattice`. The decisions of $a = b$, $a \le b$ and $a < b$ come from {term}`classical decidability <Classical decidability>`, through `open scoped Classical`, so no program decides them.

Real number
: The type `Real`, written $\mathbb R$, is the structure with one field, `cauchy`, an element of the {term}`Cauchy completion` `CauSeq.Completion.Cauchy abs` of the {term}`rational numbers <Rational number>`, where $\mathrm{abs}$ is the {term}`lattice absolute value`. Its constructor is `ofCauchy`, and we write $\langle c\rangle$ for `ofCauchy c`. The kernel adds the recursor `Real.rec`, with `Real.rec f ⟨c⟩ ≡ f c`.

Real order
: For {term}`real numbers <Real number>` $\langle x\rangle$ and $\langle y\rangle$, `Real.lt ⟨x⟩ ⟨y⟩` is `Quotient.liftOn₂ x y (f g ↦ f < g)`: the {term}`order on sequences <Cauchy sequence order>`, passed to the {term}`quotient <Quotient>` with the {term}`two-argument lift <Quotient lifts and maps>`. Then $x \le y$ is the {term}`disjunction` $x < y \lor x = y$, with {term}`equality <Equality>`.

Real partial order
: The instance `Real.partialOrder` of the {term}`partial order` class on the {term}`real numbers <Real number>` takes $\le$ and $<$ from the {term}`real order`.

Real supremum and infimum
: For a {term}`set <Set>` $s$ of {term}`real numbers <Real number>`, `sSup s` is `Classical.choose` of the proof that $s$ has a least upper bound if $s$ is nonempty and bounded above, and $0$ otherwise, with {term}`upper and lower bounds`, {term}`if-then-else <If-then-else>` and {term}`Classical choose`. The condition is decided by {term}`classical decidability <Classical decidability>`, so the definition is `noncomputable`. Then `sInf s` is `−sSup (−s)`, with {term}`real arithmetic` and the {term}`conjunction` "nonempty and bounded above" in the condition.

Set
: For a type $\alpha$, `Set α` is the structure with one field, `Mem : α → Prop`, and the constructor `ofPred`: a set is a property of elements of $\alpha$. $a \in s$ means `s.Mem a`. The empty set $\emptyset$ is `ofPred (x ↦ False)`, using {term}`False`. For a type with negation, $-s$ is `ofPred (x ↦ −x ∈ s)`. $s$ is nonempty, `s.Nonempty`, when $\exists x, x \in s$ (an {term}`existential quantifier <Existential quantifier>`).

Setoid
: A setoid on a type $\alpha$ is a relation on $\alpha$, written $a \approx b$, together with a proof that it is an equivalence relation: $x \approx x$ for every $x$, $x \approx y$ implies $y \approx x$, and $x \approx y$ and $y \approx z$ imply $x \approx z$. In Lean it is the class `Setoid α`, whose field `r : α → α → Prop` is the relation and whose field `iseqv` is the proof.

Strict ordered ring
: For a {term}`commutative ring` $\alpha$ with an order, here always a {term}`linear order`, `IsStrictOrderedRing α` is the class of proofs of these laws: $a \le b \to c + a \le c + b$; $c + a \le c + b \to a \le b$; $0 \le 1$; $\exists\,a\,b, a \ne b$ (an {term}`existential quantifier <Existential quantifier>`, with {term}`negation <Negation>` and {term}`equality <Equality>`); $0 < a \to b < c \to a \cdot b < a \cdot c$; and $0 < a \to b < c \to b \cdot a < c \cdot a$. It has no operations of its own, so it is a proposition: the ring and the order fit together.

Subtype
: For a predicate $p : \alpha \to \mathrm{Prop}$, the subtype `{x : α // p x}` (Lean's `Subtype p`) is the structure with the fields `val : α` and `property : p val`. Its elements are the pairs `⟨a, h⟩` of an $a : \alpha$ and a proof $h$ of $p\,a$.

True
: The proposition `True` is the inductive type with the single constructor `True.intro : True`, so it always holds.

Upper and lower bounds
: For a {term}`set <Set>` $s$ in a type with an order, `upperBounds s` is the set `ofPred (x ↦ ∀ a ∈ s, a ≤ x)` of the elements above every element of $s$, and `lowerBounds s` is the set of the elements below every element of $s$. $s$ is bounded above, `BddAbove s`, when `upperBounds s` is nonempty, and bounded below, `BddBelow s`, when `lowerBounds s` is. $a$ is a least upper bound of $s$, `IsLUB s a`, when $a \in$ `upperBounds s` and $a \in$ `lowerBounds (upperBounds s)` (a {term}`conjunction`): $a$ is an upper bound and is below every upper bound. Dually, `IsGLB s a` says that $a$ is a greatest lower bound.

Well-Founded
: (Of a structure) all terms within the structure are either primitive, or {term}`defined <definition>` in terms of primitives (there are no infinitely descending chains of definitions).
:::
