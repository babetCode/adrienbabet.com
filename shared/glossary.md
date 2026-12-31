% Single source of glossary terms; included by sites/<book>/glossary.md
:::{glossary}  
Abbreviation {tags}`math, logic`
: (Of a {term}`definition`) in every sentence, its {term}`definiendum` may be replaced by its {term}`definiens`, and the reverse, whatever is substituted for their variables. 

Absolute value {tags}`math`
: For an element $a$ of an {term}`ordered field`, the absolute value of $a$ is $|a| := \max(a, -a)$ ({term}`maximum`).

Absolute value in Lean {tags}`math, type theory`
: For {term}`commutative rings <Commutative ring in Lean>` $R$ and $S$, with a {term}`partial order <Partial order in Lean>` on $S$, a function $f : R \to S$ is an absolute value, `IsAbsoluteValue f`, when for all $x, y : R$: $0 \le f\,x$; $f\,x = 0 \leftrightarrow x = 0$ (using {term}`equality <Equality in Lean>` and {term}`logical equivalence <Logical equivalence in Lean>`); $f\,(x + y) \le f\,x + f\,y$; and $f\,(x \cdot y) = f\,x \cdot f\,y$.

Absolutely convergent series {tags}`math, real analysis`
: A {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` has an absolutely convergent series when the sequence $(|a_n|)_{n \in \mathbb N}$ has a {term}`convergent series` ({term}`absolute value`).

Abstract theory {tags}`math, logic`
: (Of a list of {term}`characterizations <Characterization>`) the propositions which can be proved using no properties of their objects except the ones which the characterizations require. 

Accessibility in Lean {tags}`math, lean-lang, type theory`
: For a relation $r$ on a type $\alpha$, `Acc r` is the inductive family of propositions with one constructor, `Acc.intro x : (∀ y, r y x → Acc r y) → Acc r x`: an element $x$ is accessible when every $y$ with $r\,y\,x$ is. The kernel adds the recursor `Acc.rec`.

Almost everywhere {tags}`math, measure theory`
: For a {term}`measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, a property of the elements of $\Omega$ holds almost everywhere when the set of the $\omega \in \Omega$ without the property is a {term}`subset` of a {term}`null set`.

Almost sure convergence {tags}`math, probability theory`
: {term}`Random variables <Random variable>` $X_0, X_1, \ldots$ on a {term}`probability space` converge almost surely to a random variable $X$ on it when $X_n(\omega) \to X(\omega)$ for {term}`almost every <Almost everywhere>` $\omega$ ({term}`convergent sequence`).

Archimedean in Lean {tags}`math, type theory`
: A {term}`commutative ring <Commutative ring in Lean>` $\alpha$ with a {term}`partial order <Partial order in Lean>` is Archimedean, `Archimedean α`, when for all $x, y : \alpha$ with $0 < y$ there is a {term}`natural number <Natural number in Lean>` $n$ with $x \le n \bullet y$ (an {term}`existential quantifier <Existential quantifier in Lean>`), where $n \bullet y$ is the scalar multiple `nsmul n y` of the commutative ring.

Assumption {tags}`math, logic`
: A {term}`theorem node` which gives no proof of its proposition. 

Basis {tags}`math, linear algebra`
: For a {term}`subspace` $V$ of $\mathbb R^n$, a basis of $V$ is a list $v_1, \ldots, v_k$ of {term}`linearly independent` vectors in $V$ whose {term}`span` is $V$.

Best linear unbiased estimator {tags}`math, kalman filtering`
: For a {term}`linear model` $y = A x + n$, a best linear unbiased estimator of $x$ is an {term}`unbiased linear estimator` $K^* y$ whose error covariance $\operatorname{Cov}(K^* y - x)$ is at most $\operatorname{Cov}(K y - x)$ in the {term}`Loewner order` for every unbiased linear estimator $K y$ ({term}`covariance matrix`).

Biconditional in ZFC {tags}`math, logic, set theory`
: For {term}`formulas <Formula in ZFC>` $\varphi$ and $\psi$, $\varphi \leftrightarrow \psi :\Leftrightarrow (\varphi \to \psi) \land (\psi \to \varphi)$, read "$\varphi$ if and only if $\psi$" ({term}`implication <Implication in ZFC>`).

Bijection in ZFC {tags}`math, set theory`
: A {term}`function <Function in ZFC>` $f : A \to B$ is a bijection when, for all $a, a' \in A$, $f(a) = f(a')$ implies $a = a'$, and every $b \in B$ is $f(a)$ for some $a \in A$.

Bilinear form {tags}`math, linear algebra`
: For an $m \times n$ {term}`matrix` $A$ and {term}`vectors <Vector>` $x \in \mathbb R^m$ and $y \in \mathbb R^n$, the real number $x^\top A y := x^\top (A y)$ is the {term}`dot product` of $x$ with the {term}`matrix-vector product` $A y$.

Binary operation in ZFC {tags}`math, set theory`
: A binary operation on a {term}`set <Set in ZFC>` $A$ is a {term}`function <Function in ZFC>` $\ast : A \times A \to A$, and $a \ast b$ denotes its value at $(a, b)$ ({term}`Cartesian product <Cartesian product in ZFC>`).

Blended variance {tags}`math, probability theory, kalman filtering`
: For {term}`real numbers <Real number>` $P$ and $R$, the blended variance is the function $v : \mathbb R \to \mathbb R$ with $v(a) := (1 - a)^2 P + a^2 R$ for every $a \in \mathbb R$ ({term}`power`).

Block diagonal matrix {tags}`math, linear algebra`
: For {term}`natural numbers <Natural number>` $p$ and $s$, a {term}`matrix` $M \in \mathbb R^{ps \times ps}$ is block diagonal, for blocks of size $s \times s$, when its {term}`blocks <Block of a matrix>` $M_{[k, l]}$ with $k \neq l$ are {term}`zero matrices <Zero matrix>`.

Block matrix {tags}`math, linear algebra`
: For {term}`matrices <Matrix>` $A \in \mathbb R^{m_1 \times n_1}$, $B \in \mathbb R^{m_1 \times n_2}$, $C \in \mathbb R^{m_2 \times n_1}$ and $D \in \mathbb R^{m_2 \times n_2}$, the block matrix $\begin{bmatrix} A & B \\ C & D \end{bmatrix}$ is the $(m_1 + m_2) \times (n_1 + n_2)$ matrix whose entry, for $i \le m_1$ and $j \le n_1$, is $A_{ij}$ in row $i$ and column $j$, $B_{ij'}$ in row $i$ and column $n_1 + j'$, $C_{i'j}$ in row $m_1 + i'$ and column $j$, and $D_{i'j'}$ in row $m_1 + i'$ and column $n_1 + j'$, for $i' \le m_2$ and $j' \le n_2$.

Block of a matrix {tags}`math, linear algebra`
: For {term}`natural numbers <Natural number>` $p$, $q$, $s$ and $t$, a {term}`matrix` $M \in \mathbb R^{ps \times qt}$, $k \in \{1, \ldots, p\}$ and $l \in \{1, \ldots, q\}$, the block $M_{[k, l]}$ of $M$ is the $s \times t$ matrix with entries $(M_{[k, l]})_{ij} := M_{(k - 1)s + i, \, (l - 1)t + j}$.

Block tridiagonal matrix {tags}`math, linear algebra`
: For {term}`natural numbers <Natural number>` $p$ and $s$, a {term}`matrix` $M \in \mathbb R^{ps \times ps}$ is block tridiagonal, for blocks of size $s \times s$, when its {term}`blocks <Block of a matrix>` $M_{[k, l]}$ with $k + 1 < l$ or $l + 1 < k$ are {term}`zero matrices <Zero matrix>`.

Boolean and in Lean {tags}`math, lean-lang, type theory`
: For {term}`Booleans <Boolean in Lean>` $a$ and $b$, `a && b` (Lean's `Bool.and`) is defined by recursion on $a$: `false && b := false` and `true && b := b`.

Boolean in Lean {tags}`math, lean-lang, type theory`
: The type `Bool` is the inductive type with the two constructors `false` and `true`. The kernel adds the recursor `Bool.rec`, with `Bool.rec f t false ≡ f` and `Bool.rec f t true ≡ t`.

Boolean reflection in Lean {tags}`math, lean-lang, logic, type theory`
: For a {term}`Boolean <Boolean in Lean>` $b$ and a proposition $p$, `Bool.Reflects b p` is defined by recursion on $b$: `Bool.Reflects false p := ¬p` and `Bool.Reflects true p := p`, using {term}`negation <Negation in Lean>`.

Borel set {tags}`math, measure theory`
: A {term}`subset` $A$ of the set $\mathbb R$ of {term}`real numbers <Real number>` is a Borel set when $A \in \mathcal A$ for every {term}`σ-algebra <Sigma-algebra>` $\mathcal A$ on $\mathbb R$ that contains the set $\{x \in \mathbb R : x \le t\}$ for every $t \in \mathbb R$.

Borel set of Euclidean space {tags}`math, measure theory`
: For a {term}`natural number` $n \ge 1$, a {term}`subset` $A$ of $\mathbb R^n$ ({term}`Euclidean space`) is a Borel set of $\mathbb R^n$ when $A \in \mathcal A$ for every {term}`σ-algebra <Sigma-algebra>` $\mathcal A$ on $\mathbb R^n$ that contains the set $\{x \in \mathbb R^n : x_i \le t\}$ for every $i \in \{1, \ldots, n\}$ and every $t \in \mathbb R$.

Bounded above {tags}`math`
: A {term}`subset` $S$ of a set $A$ with a {term}`partial order` is bounded above when some element of $A$ is an {term}`upper bound` of $S$.

Bounded above in Lean {tags}`math, type theory`
: In a {term}`partial order <Partial order in Lean>`, a {term}`set <Set in Lean>` $s$ is bounded above, `BddAbove s`, when its {term}`upper bounds <Upper bounds in Lean>` form a {term}`nonempty set <Nonempty set in Lean>`, `(upperBounds s).Nonempty`.

Bounded below {tags}`math`
: A {term}`subset` $S$ of a set $A$ with a {term}`partial order` is bounded below when some element of $A$ is a {term}`lower bound` of $S$.

Bounded below in Lean {tags}`math, type theory`
: In a {term}`partial order <Partial order in Lean>`, a {term}`set <Set in Lean>` $s$ is bounded below, `BddBelow s`, when its {term}`lower bounds <Lower bounds in Lean>` form a {term}`nonempty set <Nonempty set in Lean>`, `(lowerBounds s).Nonempty`.

Bounded set {tags}`math, real analysis`
: A {term}`subset` $S$ of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`Euclidean space`), is bounded when some real number $R$ has $d(x, 0) \le R$ for every $x \in S$, where in $\mathbb R^n$ the $0$ is the point $(0, \ldots, 0)$ ({term}`Euclidean distance`).

Cartesian product {tags}`math`
: For {term}`sets <Set>` $A$ and $B$ with a {term}`disjoint union` $A \sqcup B$ and its functions $\iota_1$ and $\iota_2$, the Cartesian product $A \times B$ is the set of the functions $p : \{1, 2\} \to A \sqcup B$ ({term}`function set`) with $p(1) = \iota_1(a)$ for some $a \in A$ and $p(2) = \iota_2(b)$ for some $b \in B$; the function with these two values is written $(a, b)$.

Cartesian product in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $A$ and $B$, $A \times B := \{p \in \mathcal P(\mathcal P(A \cup B)) : p = (a, b) \text{ for some } a \in A \text{ and some } b \in B\}$ ({term}`ordered pair <Ordered pair in ZFC>`, {term}`power set <Power set in ZFC>`, {term}`union <Union of two sets in ZFC>`).

Cauchy completion constants in Lean {tags}`math, number systems, type theory`
: The constants $0$, $1$, `natCast n`, `intCast z`, `ratCast q` and `nnratCast q` of the {term}`Cauchy completion <Cauchy completion in Lean>`, for a {term}`natural number <Natural number in Lean>` $n$, an {term}`integer <Integer in Lean>` $z$, a {term}`rational number <Rational number in Lean>` $q$ and a {term}`nonnegative rational <Nonnegative rational in Lean>` $q$, are classes of constant sequences: $0$, $1$, `ratCast q` and `nnratCast q` are `ofRat 0`, `ofRat 1` and `ofRat q` ({term}`Cauchy completion embedding <Cauchy completion embedding in Lean>`), and `natCast n` and `intCast z` are `mk` of the {term}`constants <Cauchy sequence constants in Lean>` `natCast n` and `intCast z` of the Cauchy sequence type.

Cauchy completion embedding in Lean {tags}`math, number systems, type theory`
: For a {term}`rational number <Rational number in Lean>` $x$, `ofRat x` is the element `mk (const x)` of the {term}`Cauchy completion <Cauchy completion in Lean>`: the class of the {term}`constant sequence <Constant Cauchy sequence in Lean>` `const x`.

Cauchy completion in Lean {tags}`math, number systems, type theory`
: The Cauchy completion of $\mathbb Q$, `CauSeq.Completion.Cauchy abs`, is the {term}`quotient <Quotient in Lean>` of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` by the {term}`Cauchy sequence equivalence <Cauchy sequence equivalence in Lean>`. The class `⟦f⟧` of a sequence $f$ is written `mk f`.

Cauchy completion inverse in Lean {tags}`math, number systems, type theory`
: On the {term}`Cauchy completion <Cauchy completion in Lean>`, $x^{-1}$ is `Quotient.liftOn x (f ↦ mk (if h : LimZero f then 0 else inv f h))`, using the {term}`quotient <Quotient in Lean>`, its {term}`lift <Quotient lift in Lean>`, the {term}`dependent if-then-else <Dependent if-then-else in Lean>`, {term}`limit zero <Limit zero in Lean>`, the {term}`Cauchy sequence inverse <Cauchy sequence inverse in Lean>` and the {term}`Cauchy sequence constants <Cauchy sequence constants in Lean>`, with `LimZero f` decided by {term}`classical decidability <Classical decidability in Lean>`.

Cauchy completion operations in Lean {tags}`math, number systems, type theory`
: The operations on the {term}`Cauchy completion <Cauchy completion in Lean>` are the {term}`Cauchy sequence operations <Cauchy sequence operations in Lean>` passed to the quotient: addition, multiplication and subtraction by `Quotient.map₂` (the {term}`two-argument map <Quotient two-argument map in Lean>`), and negation, the scalar multiple and the power by `Quotient.map` (the {term}`quotient map <Quotient map in Lean>`).

Cauchy sequence {tags}`math, real analysis`
: A {term}`sequence` $(a_n)_{n \in \mathbb N}$ of elements of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`Euclidean space`), is a Cauchy sequence when for every real number $\varepsilon > 0$ some $N \in \mathbb N$ has $d(a_m, a_n) < \varepsilon$ for all $m, n \in \mathbb N$ with $m \ge N$ and $n \ge N$ ({term}`Euclidean distance`).

Cauchy sequence constants in Lean {tags}`math, number systems, type theory`
: The constants $0$, $1$, `natCast n` and `intCast z` of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>`, for a {term}`natural number <Natural number in Lean>` $n$ and an {term}`integer <Integer in Lean>` $z$, are the {term}`constant sequences <Constant Cauchy sequence in Lean>` `const 0`, `const 1`, `const (natCast n)` and `const (intCast z)`, with the constants of the {term}`rational commutative ring <Rational commutative ring in Lean>`.

Cauchy sequence equivalence in Lean {tags}`math, number systems, type theory`
: The instance `CauSeq.equiv` is the {term}`setoid <Setoid in Lean>` on the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` with $f \approx g$ when `LimZero (f − g)`: two sequences are equivalent when their difference has {term}`limit zero <Limit zero in Lean>`, with the difference from the {term}`Cauchy sequence operations <Cauchy sequence operations in Lean>`.

Cauchy sequence in Lean {tags}`math, number systems, type theory`
: A sequence $f : \mathbb N \to \mathbb Q$ of {term}`rational numbers <Rational number in Lean>` is a Cauchy sequence, `IsCauSeq abs f`, when for every $\varepsilon > 0$ there is an index $i$ with $\mathrm{abs}\,(f\,j - f\,i) < \varepsilon$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier in Lean>`, with the {term}`natural number order <Natural number order in Lean>`). Here $\mathrm{abs}$ is the {term}`lattice absolute value <Lattice absolute value in Lean>`, and the arithmetic and order are those of the {term}`rational field <Rational field in Lean>` and the {term}`rational linear order <Rational linear order in Lean>`.

Cauchy sequence inverse in Lean {tags}`math, number systems, type theory`
: For an element $f$ of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` and a proof $h_f$ of $\lnot$`LimZero f` ({term}`negation <Negation in Lean>` of {term}`limit zero <Limit zero in Lean>`), `CauSeq.inv f h_f` is the sequence $n \mapsto (f\,n)^{-1}$, with the inverse from the {term}`rational field <Rational field in Lean>`.

Cauchy sequence lattice operations in Lean {tags}`math, number systems, type theory`
: The join $\sqcup$ and the meet $\sqcap$ on the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` act pointwise: for $\star$ each of $\sqcup$ and $\sqcap$, $f \star g$ is the sequence $n \mapsto f\,n \star g\,n$, with the join and meet of the {term}`lattice of a linear order <Lattice of a linear order in Lean>` for the {term}`rational linear order <Rational linear order in Lean>`, together with a proof that this sequence is a {term}`Cauchy sequence <Cauchy sequence in Lean>`.

Cauchy sequence operations in Lean {tags}`math, number systems, type theory`
: The ring operations on the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` act pointwise, with the operations of the {term}`rational commutative ring <Rational commutative ring in Lean>`: for each of addition, multiplication, subtraction, negation, the power $x^m$ by a {term}`natural number <Natural number in Lean>` $m$ and the scalar multiple $c \bullet x$, the operation applied to sequences $f$ and $g$ is the sequence $n \mapsto f\,n \star g\,n$ for a binary operation $\star$, and $n \mapsto \star\,(f\,n)$ for a unary one, together with a proof that this sequence is a {term}`Cauchy sequence <Cauchy sequence in Lean>`.

Cauchy sequence order in Lean {tags}`math, number systems, type theory`
: For elements $f$ and $g$ of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>`, $f \le g$ is the {term}`disjunction <Disjunction in Lean>` $f < g \lor f \approx g$, with the {term}`strict order <Cauchy sequence strict order in Lean>` and the {term}`Cauchy sequence equivalence <Cauchy sequence equivalence in Lean>`.

Cauchy sequence strict order in Lean {tags}`math, number systems, type theory`
: For elements $f$ and $g$ of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>`, $f < g$ is `Pos (g − f)`: the difference $g - f$, from the {term}`Cauchy sequence operations <Cauchy sequence operations in Lean>`, is {term}`positive <Positive Cauchy sequence in Lean>`.

Cauchy sequence type in Lean {tags}`math, number systems, type theory`
: `CauSeq ℚ abs` is the {term}`subtype <Subtype in Lean>` `{f : ℕ → ℚ // IsCauSeq abs f}` of the {term}`Cauchy sequences <Cauchy sequence in Lean>` of {term}`rational numbers <Rational number in Lean>`.

Characterization {tags}`math, logic`
: (Of a kind of object) an {term}`intensional definition` whose requirements are properties the object must have, and which does not say what the object is made of.

Circular definition {tags}`math, logic`
: (Of a term) a definition that uses the term itself, directly or through the definitions of the terms it uses, and is not a {term}`recursive definition`.

Classical choose in Lean {tags}`math, lean-lang, logic, type theory`
: For a predicate $p$ on a type $\alpha$ and a proof $h$ of the {term}`existential quantifier <Existential quantifier in Lean>` $\exists x, p\,x$, `Classical.choose h` is the `val` field of the {term}`indefinite description <Indefinite description in Lean>` `Classical.indefiniteDescription p h`, an element of $\alpha$.

Classical decidability in Lean {tags}`math, lean-lang, logic, type theory`
: For every proposition $p$, `Classical.propDecidable p : Decidable p` is `Classical.choice _`, where the proof `_` that `Decidable p` is a {term}`nonempty type <Nonempty type in Lean>` is built by cases on the law of excluded middle, $p \lor \lnot p$: from a proof $h$ of $p$ it is `⟨isTrue h⟩`, a {term}`decision from a proof <Decision from a proof in Lean>`, and from a proof $h$ of $\lnot p$ it is `⟨isFalse h⟩`, a {term}`decision from a disproof <Decision from a disproof in Lean>`. It decides $p$ as a {term}`decidable proposition <Decidable proposition in Lean>`.

Closed interval {tags}`math, real analysis`
: For {term}`real numbers <Real number>` $a$ and $b$, the closed interval from $a$ to $b$ is $[a, b] := \{t \in \mathbb R : a \le t \le b\}$; the closed intervals $[a, \infty)$ and $(-\infty, b]$ have the same definition without the condition at $\infty$ or $-\infty$.

Closed set {tags}`math, real analysis`
: A {term}`subset` $C$ of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`Euclidean space`), is closed when its complement $X \setminus C$ is an {term}`open set` ({term}`difference`).

Column of a matrix {tags}`math, linear algebra`
: For an $m \times n$ {term}`matrix` $A$ and $j \in \{1, \ldots, n\}$, the $j$-th column of $A$ is the {term}`vector` in $\mathbb R^m$ with coordinates $A_{1j}, \ldots, A_{mj}$.

Column space {tags}`math, linear algebra`
: For a {term}`matrix` $A \in \mathbb R^{m \times n}$, the column space of $A$ is the set $\operatorname{col} A := \{y \in \mathbb R^m : y = A x \text{ for some } x \in \mathbb R^n\}$ ({term}`matrix-vector product`).

Commutative ring {tags}`math`
: A commutative ring is a {term}`set <Set>` $R$ with elements $0$ and $1$ and operations that give $a + b$, $a \cdot b$ and $-a$ in $R$ for all $a, b \in R$, such that, for all $a, b, c \in R$: $(a + b) + c = a + (b + c)$, $a + b = b + a$, $0 + a = a$, $-a + a = 0$, $(a \cdot b) \cdot c = a \cdot (b \cdot c)$, $a \cdot b = b \cdot a$, $1 \cdot a = a$ and $a \cdot (b + c) = a \cdot b + a \cdot c$.

Commutative ring in Lean {tags}`math, type theory`
: For a type $\alpha$, an instance of the class `CommRing α` provides $0, 1 : \alpha$, the operations $+$, $\cdot$, $-a$ and $a - b$, scalar multiples `nsmul : ℕ → α → α` and `zsmul : ℤ → α → α`, powers `npow : ℕ → α → α`, and casts `natCast : ℕ → α` and `intCast : ℤ → α` from the {term}`natural numbers <Natural number in Lean>` and the {term}`integers <Integer in Lean>`. Its laws, stated with {term}`equality <Equality in Lean>`, are: $+$ is associative and commutative, $0 + a = a + 0 = a$, $-a + a = 0$, and $a - b = a + -b$; $\cdot$ is associative and commutative, $1 \cdot a = a \cdot 1 = a$, $0 \cdot a = a \cdot 0 = 0$, and $\cdot$ distributes over $+$; `nsmul 0 a = 0` and `nsmul (succ n) a = nsmul n a + a`; `zsmul 0 a = 0`, `zsmul (ofNat (succ n)) a = zsmul (ofNat n) a + a`, and `zsmul (negSucc n) a = −zsmul (ofNat (succ n)) a`; `npow 0 a = 1` and `npow (succ n) a = npow n a · a`; `natCast 0 = 0` and `natCast (succ n) = natCast n + 1`; and `intCast (ofNat n) = natCast n` and `intCast (negSucc n) = −natCast (succ n)`.

Commutative ring in ZFC {tags}`math, set theory`
: A commutative ring in ZFC is a {term}`set <Set in ZFC>` $R$ with elements $0$ and $1$, {term}`binary operations <Binary operation in ZFC>` $+$ and $\cdot$ on $R$ and a {term}`function <Function in ZFC>` $- : R \to R$ such that, for all $a, b, c \in R$: $(a + b) + c = a + (b + c)$, $a + b = b + a$, $0 + a = a$, $-a + a = 0$, $(a \cdot b) \cdot c = a \cdot (b \cdot c)$, $a \cdot b = b \cdot a$, $1 \cdot a = a$ and $a \cdot (b + c) = a \cdot b + a \cdot c$.

Compact set {tags}`math, real analysis`
: A {term}`subset` $K$ of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`Euclidean space`), is compact when for every {term}`family` $(U_i)_{i \in I}$ of {term}`open sets <Open set>` of $X$ whose {term}`union <Indexed union>` contains $K$, some {term}`finite <Finite set>` subset $J$ of $I$ has $K \subseteq \bigcup_{i \in J} U_i$.

Comparison by less and equal in Lean {tags}`math, lean-lang, type theory`
: For a type with $<$ and $=$ both {term}`decidable <Decidable proposition in Lean>`, `compareOfLessAndEq x y` is the {term}`ordering <Ordering in Lean>` `if x < y then lt else if x = y then eq else gt`, using {term}`if-then-else <If-then-else in Lean>`.

Complete ordered field {tags}`math, number systems`
: An {term}`ordered field` is complete when every {term}`nonempty <Nonempty set>` {term}`subset` of it that is {term}`bounded above` has a {term}`least upper bound`.

Conceptual link {tags}`math, logic`
: A relationship of motivation or history between two nodes of a {term}`dependency graph`, which is not one of the graph's edges. 

Conditional definition {tags}`math, logic`
: (Of a term) a definition that applies only when a stated condition holds.

Conditional density {tags}`math, probability theory`
: For {term}`random vectors <Random vector>` $X$ in $\mathbb R^n$ and $Z$ in $\mathbb R^m$ whose {term}`stacked vector` has {term}`density <Density of a random vector>` $f$, and for $z \in \mathbb R^m$ with $0 < f_Z(z) < \infty$, where $f_Z(z) = \int f(x, z) \, dx$, the conditional density of $X$ given $Z = z$ is the function $f_{X|Z}(\cdot \mid z)$ on $\mathbb R^n$ with $f_{X|Z}(x \mid z) := f(x, z) / f_Z(z)$ ({term}`Lebesgue integral`).

Conditional mean {tags}`math, probability theory`
: For {term}`random vectors <Random vector>` $X$ and $Z$ with a {term}`conditional density` $f_{X|Z}(\cdot \mid z)$ at $z$ such that each function $x \mapsto x_i f_{X|Z}(x \mid z)$ is {term}`integrable <Integrable function>` for {term}`Lebesgue measure`, the conditional mean of $X$ given $Z = z$ is the vector $E[X \mid Z = z]$ with coordinates $E[X \mid Z = z]_i := \int x_i \, f_{X|Z}(x \mid z) \, dx$ ({term}`integral of an integrable function`).

Conditional probability {tags}`math, probability theory`
: For events $A$ and $B$ of a {term}`probability space` with $\mu(B) > 0$, the conditional probability of $A$ given $B$ is $\mu(A \mid B) := \mu(A \cap B)/\mu(B)$ ({term}`intersection`).

Conditionally complete linear order in Lean {tags}`math, type theory`
: For a type $\alpha$, an instance of the class `ConditionallyCompleteLinearOrder α` is a {term}`lattice <Lattice in Lean>` on $\alpha$ together with functions `sSup, sInf : Set α → α` on {term}`sets <Set in Lean>`, a proof of $a \le b \lor b \le a$ for all $a$ and $b$ (a {term}`disjunction <Disjunction in Lean>`), {term}`decisions <Decidable proposition in Lean>` of $a \le b$, $a = b$ and $a < b$, and a function `compare`, with these laws for every set $s$: if $s$ is {term}`nonempty <Nonempty set in Lean>` and {term}`bounded above <Bounded above in Lean>`, then `IsLUB s (sSup s)` ({term}`least upper bound <Least upper bound in Lean>`); if $s$ is nonempty and {term}`bounded below <Bounded below in Lean>`, then `IsGLB s (sInf s)` ({term}`greatest lower bound <Greatest lower bound in Lean>`); if $s$ is not bounded above, then `sSup s = sSup ∅`, and if $s$ is not bounded below, then `sInf s = sInf ∅` ({term}`negation <Negation in Lean>`, {term}`equality <Equality in Lean>`, {term}`empty set <Empty set in Lean>`); and `compare a b = compareOfLessAndEq a b` ({term}`comparison by less and equal <Comparison by less and equal in Lean>`).

Conjunction in Lean {tags}`math, lean-lang, logic, type theory`
: For propositions $a$ and $b$, the conjunction $a \land b$ (Lean's `And a b`) is the structure with the single constructor `And.intro : a → b → a ∧ b`. Its fields `left : a` and `right : b` are the two proofs.

Conservative {tags}`math, logic`
: (Of a definition) every sentence that does not use the defined term, and is provable with the definition, is provable without it.

Constant Cauchy sequence in Lean {tags}`math, number systems, type theory`
: For a {term}`rational number <Rational number in Lean>` $x$, `const x` is the element of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` with `const x n := x` for every $n$, together with a proof that it is a {term}`Cauchy sequence <Cauchy sequence in Lean>`.

Construction {tags}`math, logic`
: (Of an object meeting a {term}`characterization`) a definition of the object from objects that already exist, together with a proof that it has the properties of the characterization.

Continuous function {tags}`math, real analysis`
: For {term}`subsets <Subset>` $S$ of $X$ and $T$ of $Y$, where each of $X$ and $Y$ is $\mathbb R$ or some $\mathbb R^n$ ({term}`Euclidean space`), a function $f : S \to T$ is continuous at $x \in S$ when for every real number $\varepsilon > 0$ some real number $\delta > 0$ has $d(f(y), f(x)) < \varepsilon$ for every $y \in S$ with $d(y, x) < \delta$ ({term}`Euclidean distance`); $f$ is continuous when it is continuous at every $x \in S$.

Convergence in distribution {tags}`math, probability theory`
: {term}`Random variables <Random variable>` $X_0, X_1, \ldots$, each on some {term}`probability space`, converge in distribution to a random variable $X$ when $F_{X_n}(t) \to F_X(t)$ for every $t \in \mathbb R$ at which $F_X$ is {term}`continuous <Continuous function>` ({term}`distribution function`, {term}`convergent sequence`).

Convergence in probability {tags}`math, probability theory`
: {term}`Random variables <Random variable>` $X_0, X_1, \ldots$ on a {term}`probability space` converge in probability to a random variable $X$ on it when $\mu(\{\omega : |X_n(\omega) - X(\omega)| \ge \varepsilon\}) \to 0$ for every real $\varepsilon > 0$ ({term}`convergent sequence`).

Convergent sequence {tags}`math, real analysis`
: A {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` converges to a real number $L$, written $a_n \to L$, when for every real number $\varepsilon > 0$ some $N \in \mathbb N$ has $|a_n - L| < \varepsilon$ for every $n \in \mathbb N$ with $n \ge N$ ({term}`absolute value`); it is convergent when it converges to some real number.

Convergent sequence in Euclidean space {tags}`math, real analysis`
: A {term}`sequence` $(x_k)_{k \in \mathbb N}$ of points of $\mathbb R^n$ ({term}`Euclidean space`) converges to a point $x \in \mathbb R^n$, written $x_k \to x$, when the sequence of the distances $d(x_k, x)$ converges to $0$ ({term}`Euclidean distance`, {term}`convergent sequence`).

Convergent series {tags}`math, real analysis`
: A {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` has a convergent series when its {term}`partial sums <Partial sum>` form a {term}`convergent sequence`.

Convex function {tags}`math, real analysis`
: For an {term}`interval` $I$, a {term}`function` $\varphi : I \to \mathbb R$ is convex when $\varphi(t a + (1 - t) b) \le t \varphi(a) + (1 - t) \varphi(b)$ for all $a, b \in I$ and every {term}`real number` $t$ with $0 \le t \le 1$.

Copairing in ZFC {tags}`math, set theory`
: For {term}`functions <Function in ZFC>` $f : A \to C$ and $g : B \to C$, $[f, g] := \{p \in (A \sqcup B) \times C : p = (\iota_1(a), f(a)) \text{ for some } a \in A, \text{ or } p = (\iota_2(b), g(b)) \text{ for some } b \in B\}$ ({term}`disjoint union <Disjoint union in ZFC>`, {term}`Cartesian product <Cartesian product in ZFC>`).

Coprime in Lean {tags}`math, number systems, type theory`
: {term}`Natural numbers <Natural number in Lean>` $m$ and $n$ are coprime (Lean's `Nat.Coprime m n`) when their {term}`greatest common divisor <Greatest common divisor in Lean>` is $\mathrm{succ}\,\mathrm{zero}$, that is, $1$.

Correlation coefficient {tags}`math, probability theory`
: For a {term}`probability measure` $\mu$ and {term}`square-integrable functions <Square-integrable function>` $X$ and $Y$ whose {term}`variances <Variance>` are not $0$, the correlation coefficient of $X$ and $Y$ is $\operatorname{Cov}_\mu(X, Y) \big/ \sqrt{\operatorname{Var}_\mu(X) \operatorname{Var}_\mu(Y)}$ ({term}`covariance`, {term}`square root`).

Cosine {tags}`math, real analysis`
: The cosine is the function $\cos : \mathbb R \to \mathbb R$ with $\cos(x) := \sum_{n = 0}^\infty (-1)^n \frac{x^{2n}}{(2n)!}$ for every {term}`real number` $x$ ({term}`sum of a series`, {term}`factorial`, {term}`power`).

Countable set {tags}`math, real analysis`
: A {term}`set <Set>` $A$ is countable when it has no elements, or when some function $s : \mathbb N \to A$ has {term}`range` $A$.

Covariance {tags}`math, probability theory, kalman filtering`
: For a {term}`probability measure` $\mu$ and {term}`square-integrable functions <Square-integrable function>` $X$ and $Y$, the covariance of $X$ and $Y$ is $\operatorname{Cov}_\mu(X, Y) := E_\mu\big[(X - E_\mu X)(Y - E_\mu Y)\big]$, the {term}`mean` of the function $\omega \mapsto (X(\omega) - E_\mu X) \cdot (Y(\omega) - E_\mu Y)$.

Covariance matrix {tags}`math, probability theory, kalman filtering`
: For a {term}`random vector` $X$ in $\mathbb R^n$ whose coordinates are {term}`square-integrable <Square-integrable function>`, the covariance matrix of $X$ is $\operatorname{Cov}(X) := E\big[(X - EX)(X - EX)^\top\big]$, the {term}`mean <Mean matrix>` of the {term}`outer product` of $X - EX$ with itself ({term}`mean vector`, {term}`vector difference`).

Cross-covariance matrix {tags}`math, probability theory, kalman filtering`
: For {term}`random vectors <Random vector>` $X$ in $\mathbb R^n$ and $Y$ in $\mathbb R^m$ on the same probability space, whose coordinates are {term}`square-integrable <Square-integrable function>`, their cross-covariance matrix is $\operatorname{Cov}(X, Y) := E\big[(X - EX)(Y - EY)^\top\big]$, the {term}`mean <Mean matrix>` of the {term}`outer product` ({term}`mean vector`).

Decidable proposition in Lean {tags}`math, lean-lang, logic, type theory`
: For a proposition $p$, the class `Decidable p` is the structure with the fields `decide : Bool` and `reflects_decide : Bool.Reflects decide p`: a {term}`Boolean <Boolean in Lean>` together with a proof of the {term}`Boolean reflection <Boolean reflection in Lean>` that says it answers $p$ correctly. An instance of `Decidable p` decides $p$, and $p$ is then called decidable.

Decision from a disproof in Lean {tags}`math, lean-lang, logic, type theory`
: For a proposition $p$ and a proof $h$ of its {term}`negation <Negation in Lean>` $\lnot p$, `isFalse h : Decidable p` is `⟨false, h⟩`: the {term}`decision <Decidable proposition in Lean>` whose Boolean is `false`, with $h$ as its proof of the {term}`Boolean reflection <Boolean reflection in Lean>` `Bool.Reflects false p`, which is $\lnot p$.

Decision from a proof in Lean {tags}`math, lean-lang, logic, type theory`
: For a proposition $p$ and a proof $h$ of $p$, `isTrue h : Decidable p` is `⟨true, h⟩`: the {term}`decision <Decidable proposition in Lean>` whose Boolean is `true`, with $h$ as its proof of the {term}`Boolean reflection <Boolean reflection in Lean>` `Bool.Reflects true p`, which is $p$.

Decreasing sequence {tags}`math, real analysis`
: A {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` is decreasing when $a_{n + 1} \le a_n$ for every $n \in \mathbb N$.

Dedekind cut in ZFC {tags}`math, number systems, set theory`
: A Dedekind cut is a {term}`subset <Subset in ZFC>` $\alpha$ of $\mathbb Q$ such that $\alpha \neq \emptyset$ and $\alpha \neq \mathbb Q$; every $q \in \mathbb Q$ with $q < p$ for some $p \in \alpha$ is in $\alpha$; and every $p \in \alpha$ has $p < p'$ for some $p' \in \alpha$ ({term}`order on ℚ <Rational number order in ZFC>`).

Definiendum {tags}`math, logic`
: The thing in a {term}`definition` whose meaning is being defined.

Definiens {tags}`math, logic`
: The thing in a {term}`definition` which specifies the meaning of the {term}`definiendum`.

Definition {tags}`math, logic`
: A pairing of one thing (often a word, symbol or notation) with another thing (often words, symbols, illustrations, or gesture) that specifies what the first thing means or applies to.

Definition by cases {tags}`math, logic`
: For a statement $p$ and elements $a$ and $b$ of a {term}`set <Set>` $A$, the element $\begin{cases} a & \text{if } p, \\ b & \text{otherwise} \end{cases}$ of $A$ is $a$ if $p$ holds and $b$ if $p$ does not hold.

Definition by cases in ZFC {tags}`math, logic, set theory`
: For a {term}`formula <Formula in ZFC>` $p$ and {term}`sets <Set in ZFC>` $a$ and $b$, $\begin{cases} a & \text{if } p, \\ b & \text{otherwise} \end{cases} := \bigcup\{x \in \{a, b\} : (x = a \land p) \lor (x = b \land \lnot p)\}$ ({term}`union set <Union set in ZFC>`, {term}`pair set <Pair set in ZFC>`, {term}`set-builder notation <Set-builder notation in ZFC>`).

Definition node {tags}`math, logic`
: A node of a {term}`dependency graph` which introduces a term for a mathematical object, structure or property. 

Definitional edge {tags}`math, logic`
: An edge of a {term}`dependency graph` from a node to a {term}`definition node` whose term the first node uses. 

Density of a random vector {tags}`math, probability theory`
: A {term}`random vector` $X$ in $\mathbb R^n$ on a probability space with {term}`probability measure` $\mu$ has density $f$, a {term}`probability density` on $\mathbb R^n$, when $\mu\big(X^{-1}[A]\big) = \int_A f \, d\lambda_n$ for every {term}`Borel set <Borel set of Euclidean space>` $A$ of $\mathbb R^n$ ({term}`integral over a set`, {term}`Lebesgue measure`).

Dependency graph {tags}`math, logic`
: A graph with a node for each of a collection of definitions and propositions, and an edge from each node to every node which it depends on. 

Dependent if-then-else in Lean {tags}`math, lean-lang, type theory`
: For a {term}`decidable proposition <Decidable proposition in Lean>` $c$ and functions $t : c \to \alpha$ and $e : \lnot c \to \alpha$, `dite c t e`, written `if h : c then t h else e h`, is defined by `Bool.rec` on `decide c`, applied to `reflects_decide`. When `decide c` is `true`, `reflects_decide` is a proof of $c$, by the definition of {term}`Boolean reflection <Boolean reflection in Lean>`, and it is passed to $t$. When `decide c` is `false`, it is a proof of the {term}`negation <Negation in Lean>` $\lnot c$, and it is passed to $e$.

Derivative {tags}`math, real analysis`
: For a {term}`subset` $D$ of $\mathbb R$ and a function $f : D \to \mathbb R$ that is differentiable at $x \in D$ ({term}`differentiable function`), the derivative $f'(x)$ of $f$ at $x$ is the {term}`real number` $L$ such that $f$ has derivative $L$ at $x$; for a differentiable $f$, $f'$ is the function on $D$ with value $f'(x)$ at $x$.

Determinant {tags}`math, linear algebra`
: For a {term}`natural number` $n \ge 1$, the determinant $\det A$ of a {term}`matrix` $A \in \mathbb R^{n \times n}$ is defined by recursion on $n$: $\det [a] := a$, and for $n \ge 2$, $\det A := \sum_{j = 1}^n (-1)^{1 + j} A_{1j} \det A^{(1, j)}$ ({term}`minor matrix`, {term}`power`, {term}`finite sum`).

Diagonal matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $\Lambda$ is diagonal when $\Lambda_{ij} = 0$ for all $i, j \in \{1, \ldots, n\}$ with $i \neq j$.

Difference {tags}`math`
: For {term}`subsets <Subset>` $A$ and $B$ of a {term}`set <Set>` $X$, the difference of $A$ and $B$ is $A \setminus B := \{x \in X : x \in A \text{ and } x \notin B\}$.

Difference in Lean {tags}`math, type theory`
: For {term}`sets <Set in Lean>` $s$ and $t$ of elements of $\alpha$, $s \setminus t :=$ `{x | x ∈ s ∧ x ∉ t}`, with {term}`conjunction <Conjunction in Lean>` and {term}`negation <Negation in Lean>`.

Difference in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $A$ and $B$, $A \setminus B := \{x \in A : x \notin B\}$ ({term}`set-builder notation <Set-builder notation in ZFC>`).

Differentiable function {tags}`math, real analysis`
: For a {term}`subset` $D$ of $\mathbb R$ and an $x \in D$ that is a {term}`limit point` of $D$, a function $f : D \to \mathbb R$ has derivative $L$ at $x$ when for every real number $\varepsilon > 0$ some real number $\delta > 0$ has $\left| \frac{f(x + h) - f(x)}{h} - L \right| < \varepsilon$ for every real number $h$ with $0 < |h| < \delta$ and $x + h \in D$ ({term}`absolute value`, {term}`division`); $f$ is differentiable at $x$ when it has a derivative at $x$, and differentiable when every element of $D$ is a limit point of $D$ at which $f$ is differentiable.

Dimension {tags}`math, linear algebra`
: For a {term}`subspace` $V$ of $\mathbb R^n$, the dimension $\dim V$ of $V$ is the number $k$ of vectors in a {term}`basis` $v_1, \ldots, v_k$ of $V$.

Directed acyclic graph {tags}`math, logic`
: A collection of nodes, and of edges which each go from a node to a node, in which no path along the edges returns to the node where it started. 

Disjoint sets {tags}`math`
: Two {term}`subsets <Subset>` $A$ and $B$ of a {term}`set <Set>` $X$ are disjoint when no element of $A$ is an element of $B$.

Disjoint sets in Lean {tags}`math, type theory`
: {term}`Sets <Set in Lean>` $s$ and $t$ of elements of $\alpha$ are disjoint, `Disjoint s t`, when every set $u$ with $u \subseteq s$ and $u \subseteq t$ has $u \subseteq \emptyset$ ({term}`subset <Subset in Lean>`, {term}`empty set <Empty set in Lean>`).

Disjoint sum of finite sets in Lean {tags}`math, type theory`
: For a {term}`finite set <Finite set in Lean>` $s$ of elements of $\alpha$ and a finite set $t$ of elements of $\beta$, `s.disjSum t := ⟨map inl s.val + map inr t.val, _⟩`, a finite set of elements of the {term}`sum type <Sum type in Lean>` `α ⊕ β`, with the {term}`multiset map <Multiset map in Lean>` and {term}`multiset addition <Multiset addition in Lean>`, where the proof `_` shows that this multiset has no duplicates ({term}`multiset without duplicates <Multiset without duplicates in Lean>`).

Disjoint union {tags}`math`
: For {term}`sets <Set>` $A$ and $B$, a disjoint union of $A$ and $B$ is a set $A \sqcup B$ together with functions $\iota_1 : A \to A \sqcup B$ and $\iota_2 : B \to A \sqcup B$ such that, for all $a, a' \in A$ and $b, b' \in B$: $\iota_1(a) = \iota_1(a')$ only if $a = a'$; $\iota_2(b) = \iota_2(b')$ only if $b = b'$; $\iota_1(a) \neq \iota_2(b)$; and every element of $A \sqcup B$ is $\iota_1(a)$ for some $a \in A$ or $\iota_2(b)$ for some $b \in B$.

Disjoint union in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $A$ and $B$, the disjoint union of $A$ and $B$ is the set $A \sqcup B := (\{\emptyset\} \times A) \cup (\{\{\emptyset\}\} \times B)$ together with the {term}`functions <Function in ZFC>` $\iota_1 : A \to A \sqcup B$ and $\iota_2 : B \to A \sqcup B$ with $\iota_1(a) = (\emptyset, a)$ and $\iota_2(b) = (\{\emptyset\}, b)$ ({term}`Cartesian product <Cartesian product in ZFC>`, {term}`union <Union of two sets in ZFC>`, {term}`singleton <Singleton in ZFC>`, {term}`empty set <Empty set in ZFC>`).

Disjunction in Lean {tags}`math, lean-lang, logic, type theory`
: For propositions $a$ and $b$, the disjunction $a \lor b$ (Lean's `Or a b`) is the inductive type with the constructors `Or.inl : a → a ∨ b` and `Or.inr : b → a ∨ b`. Its recursor is proof by cases: for every proposition $c$, if $a \to c$ and $b \to c$, then $a \lor b \to c$.

Disjunction in ZFC {tags}`math, logic, set theory`
: For {term}`formulas <Formula in ZFC>` $\varphi$ and $\psi$, $\varphi \lor \psi :\Leftrightarrow \lnot(\lnot\varphi \land \lnot\psi)$, read "$\varphi$ or $\psi$".

Distribution function {tags}`math, probability theory`
: For a {term}`random variable` $X$ on a probability space with {term}`probability measure` $\mu$, the distribution function of $X$ is the function $F_X : \mathbb R \to \mathbb R$ with $F_X(t) := \mu\big(\{\omega : X(\omega) \le t\}\big)$.

Distribution of a random vector {tags}`math, probability theory`
: For a {term}`random vector` $X : \Omega \to \mathbb R^n$ on a probability space with {term}`probability measure` $\mu$, the distribution of $X$ is the function $\mu_X$ on the {term}`Borel sets <Borel set of Euclidean space>` of $\mathbb R^n$ with $\mu_X(A) := \mu\big(X^{-1}[A]\big)$ ({term}`preimage`).

Distributive lattice in Lean {tags}`math, type theory`
: For a type $\alpha$, an instance of the class `DistribLattice α` is a {term}`lattice <Lattice in Lean>` on $\alpha$ with the law $(a \sqcup b) \sqcap (a \sqcup c) \le a \sqcup (b \sqcap c)$ for all $a, b, c : \alpha$.

Division {tags}`math`
: For elements $a$ and $b$ of a {term}`field` with $b \neq 0$, $a / b := a \cdot b^{-1}$.

Dot product {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $x, y \in \mathbb R^n$, the dot product of $x$ and $y$ is the real number $x^\top y := \sum_{i = 1}^n x_i y_i$, also written $x \cdot y$ ({term}`finite sum`).

Eigenvalue {tags}`math, linear algebra`
: For an $n \times n$ {term}`matrix` $M$, an eigenvalue of $M$ is a real number $\lambda$ such that $M v = \lambda v$ for some {term}`eigenvector` $v$ of $M$.

Eigenvector {tags}`math, linear algebra`
: For an $n \times n$ {term}`matrix` $M$, an eigenvector of $M$ is a {term}`vector` $v \in \mathbb R^n$ with $v \neq 0$ such that $M v = \lambda v$ for some real number $\lambda$ ({term}`matrix-vector product`, {term}`scalar multiple of a vector`).

Elementary matrix {tags}`math, linear algebra`
: For a {term}`natural number` $m$, an $m \times m$ {term}`matrix` is an elementary matrix when it is the result of one {term}`elementary row operation` on the {term}`identity matrix` $I_m$.

Elementary row operation {tags}`math, linear algebra`
: An elementary row operation on an $m \times n$ {term}`matrix` is one of the following: exchanging two of its rows; multiplying one of its rows by a real number $c \neq 0$; adding a real multiple of one of its rows to a different row.

Eliminable {tags}`math, logic`
: (Of a definition) every sentence that uses the defined term is, by the definition, provably equivalent to a sentence that does not use it.

Empty multiset in Lean {tags}`math, type theory`
: For a type $\alpha$, the empty {term}`multiset <Multiset in Lean>` is `0 := ↑[]`, the class of the empty {term}`list <List in Lean>`.

Empty set in Lean {tags}`math, type theory`
: For a type $\alpha$, the empty {term}`set <Set in Lean>` is $\emptyset :=$ `{x | False}`, with {term}`False <False in Lean>`.

Empty set in ZFC {tags}`math, set theory`
: The empty set $\emptyset$ is the {term}`set <Set in ZFC>` with no elements: $x \notin \emptyset$ for every $x$.

Equality in Lean {tags}`math, lean-lang, logic, type theory`
: For a type $\alpha$ and $a, b : \alpha$, the proposition $a = b$ (Lean's `Eq a b`) is the inductive type with the single constructor `Eq.refl a : a = a`. The kernel adds the recursor `Eq.rec`: for every type $C\,x\,h$ given for each $x : \alpha$ and each proof $h$ of $a = x$, it turns an element $c$ of $C\,a\,(\texttt{Eq.refl}\ a)$ and a proof $h$ of $a = b$ into an element of $C\,b\,h$, with the computation rule `Eq.rec c (Eq.refl a) ≡ c`.

Equality in ZFC {tags}`math, logic, set theory`
: For {term}`sets <Set in ZFC>` $x$ and $y$, $x = y :\Leftrightarrow \forall z\,(z \in x \leftrightarrow z \in y)$ ({term}`universal quantifier <Universal quantifier in ZFC>`, {term}`biconditional <Biconditional in ZFC>`).

Equivalence class in ZFC {tags}`math, set theory`
: For an {term}`equivalence relation <Equivalence relation in ZFC>` $\sim$ on a set $A$ and an element $a \in A$, the equivalence class of $a$ is $[a] := \{x \in A : x \sim a\}$ ({term}`set-builder notation <Set-builder notation in ZFC>`).

Equivalence relation in ZFC {tags}`math, set theory`
: A {term}`relation <Relation in ZFC>` $\sim$ on a set $A$ is an equivalence relation when, for all $a, b, c \in A$: $a \sim a$; $a \sim b$ implies $b \sim a$; and $a \sim b$ and $b \sim c$ imply $a \sim c$.

Euclidean distance {tags}`math, real analysis`
: The Euclidean distance between points $x$ and $y$ of $\mathbb R^n$ ({term}`Euclidean space`) is $d(x, y) := \sqrt{\sum_{i = 1}^n (x_i - y_i)^2}$ ({term}`square root`, {term}`finite sum`, {term}`power`), and between {term}`real numbers <Real number>` $x$ and $y$ it is $d(x, y) = |x - y|$ ({term}`absolute value`).

Euclidean norm {tags}`math, linear algebra`
: For a {term}`vector` $x \in \mathbb R^n$, the Euclidean norm, or length, of $x$ is the real number $\|x\| := \sqrt{x^\top x}$ ({term}`square root`, {term}`dot product`).

Euclidean space {tags}`math, real analysis, linear algebra`
: For a {term}`natural number` $n$, $\mathbb R^n$ is the {term}`function set` of the functions $x$ from $\{k \in \mathbb N : 1 \le k \le n\}$, written $\{1, \ldots, n\}$, to $\mathbb R$; the value $x_i := x(i)$ of $x$ at $i$ is its $i$-th coordinate, and $x$ is written $(x_1, \ldots, x_n)$ ({term}`real number`).

Existential quantifier in Lean {tags}`math, lean-lang, logic, type theory`
: For a predicate $p : \alpha \to \mathrm{Prop}$, the proposition $\exists x, p\,x$ (Lean's `Exists p`) is the inductive type with the single constructor `Exists.intro (w : α) : p w → ∃ x, p x`. Its recursor proves a proposition $c$ from $\exists x, p\,x$, given a proof of $c$ from every $w$ with $p\,w$.

Explication {tags}`math, logic`
: (Of a term in use) a definition that keeps the central uses of the term and is {term}`stipulative <Stipulative definition>` on the rest.

Explicit definition {tags}`math, logic`
: (Of a term $X$) a statement that $X$ means an expression that does not contain $X$.

Exponential function {tags}`math, real analysis`
: The exponential function is the function $\exp : \mathbb R \to \mathbb R$ with $\exp(x) := \sum_{n = 0}^\infty \frac{x^n}{n!}$ for every real number $x$, also written $e^x$ ({term}`sum of a series`, {term}`factorial`, {term}`power`).

Extended nonnegative real addition {tags}`math, number systems`
: For {term}`extended nonnegative real numbers <Extended nonnegative real number>` $x$ and $y$, the sum $x + y$ is defined by cases ({term}`definition by cases`): $x + y := \begin{cases} r + s & \text{if } x = r \text{ and } y = s \text{ for nonnegative real numbers } r \text{ and } s, \\ \infty & \text{otherwise.} \end{cases}$

Extended nonnegative real multiplication {tags}`math, measure theory`
: For {term}`extended nonnegative real numbers <Extended nonnegative real number>` $x$ and $y$, the product $x \cdot y$ is defined by cases ({term}`definition by cases`): $x \cdot y := \begin{cases} r s & \text{if } x = r \text{ and } y = s \text{ for nonnegative real numbers } r \text{ and } s, \\ 0 & \text{if } x = 0 \text{ or } y = 0, \\ \infty & \text{otherwise.} \end{cases}$

Extended nonnegative real number {tags}`math, number systems`
: The extended nonnegative real numbers are the elements of $[0, \infty] := [0, \infty) \sqcup \{\infty\}$, a {term}`disjoint union` of the set $[0, \infty)$ of {term}`nonnegative real numbers <Nonnegative real number>` and a {term}`set <Set>` $\{\infty\}$ whose one element is written $\infty$. Each $r \in [0, \infty)$ is also written $r$ for its element $\iota_1(r)$ of $[0, \infty]$.

Extended nonnegative real order {tags}`math, number systems`
: For {term}`extended nonnegative real numbers <Extended nonnegative real number>` $x$ and $y$, $x \le y$ when $y = \infty$, or when $x$ and $y$ are {term}`nonnegative real numbers <Nonnegative real number>` with $x \le y$ in $\mathbb R$.

Extensional definition {tags}`math, logic`
: An {term}`ostensive definition` which is exhaustive: it lists all members of the category labeled by the term.

Factorial {tags}`math, real analysis`
: For a {term}`natural number` $n$, the factorial $n!$ is the natural number defined by recursion on $n$: $0! := 1$ and $(n + 1)! := n! \cdot (n + 1)$.

False in Lean {tags}`math, lean-lang, logic, type theory`
: The proposition `False` is the inductive type with no constructors. The kernel adds the recursor `False.rec`, which turns a proof $h$ of `False` into an element of $C\,h$, for every type $C\,h$ given for each proof $h$ of `False`.

Family {tags}`math`
: For a {term}`set <Set>` $I$, a family $(x_i)_{i \in I}$ is a {term}`function` on $I$, and $x_i$ is its value at $i \in I$.

Field {tags}`math`
: A field is a {term}`commutative ring` with $0 \neq 1$ and with an element $a^{-1}$, the inverse of $a$, for each $a \neq 0$, such that $a \cdot a^{-1} = 1$.

Field in Lean {tags}`math, type theory`
: For a type $K$, an instance of the class `Field K` is a {term}`commutative ring <Commutative ring in Lean>` together with an inverse $a^{-1}$, a division $a / b$, integer powers `zpow : ℤ → K → K`, casts `ratCast : ℚ → K` and `nnratCast : ℚ≥0 → K` from the {term}`rational numbers <Rational number in Lean>` and the {term}`nonnegative rationals <Nonnegative rational in Lean>`, and scalar multiples `qsmul : ℚ → K → K` and `nnqsmul : ℚ≥0 → K → K`. Its laws are: $a / b = a \cdot b^{-1}$; $a \ne 0 \to a \cdot a^{-1} = 1$ (using the {term}`inequality <Inequality in Lean>` and {term}`equality <Equality in Lean>`); $0^{-1} = 0$; $\exists\,a\,b, a \ne b$ (an {term}`existential quantifier <Existential quantifier in Lean>`); `zpow (ofNat zero) a = 1`, `zpow (ofNat (succ n)) a = zpow (ofNat n) a · a`, and `zpow (negSucc n) a = (zpow (ofNat (succ n)) a)⁻¹`; `ratCast q = intCast q.num / natCast q.den`; `nnratCast q = natCast (natAbs q.val.num) / natCast q.val.den`, with the {term}`absolute value <Integer absolute value in Lean>`; and `qsmul q a = ratCast q · a` and `nnqsmul q a = nnratCast q · a`.

Finite product {tags}`math, linear algebra`
: For real numbers $a_1, \ldots, a_n$, the product $\prod_{i = 1}^n a_i$ is defined by recursion on $n$: $\prod_{i = 1}^0 a_i := 1$ and $\prod_{i = 1}^{n + 1} a_i := \big(\prod_{i = 1}^n a_i\big) \cdot a_{n + 1}$ ({term}`real number`).

Finite set {tags}`math`
: A {term}`set <Set>` $S$ is finite when, for some {term}`natural number` $n$, some function $e$ from $\{k \in \mathbb N : k < n\}$ to $S$ takes every element of $S$ as its value at exactly one $k$.

Finite set in Lean {tags}`math, linear algebra, type theory`
: For a type $\alpha$, `Finset α` is the structure with the fields `val : Multiset α` and `nodup : Nodup val` ({term}`multiset <Multiset in Lean>`, {term}`multiset without duplicates <Multiset without duplicates in Lean>`). For $s$ : `Finset α`, $a \in s$ stands for $a \in s.\mathrm{val}$ ({term}`multiset membership <Multiset membership in Lean>`).

Finite set in ZFC {tags}`math, set theory`
: A {term}`set <Set in ZFC>` $s$ is finite when some {term}`bijection <Bijection in ZFC>` $e : n \to s$ exists for some {term}`natural number <Natural number in ZFC>` $n$.

Finite sum {tags}`math`
: For a {term}`finite set` $S$, a function $f$ from $S$ to a {term}`commutative ring` $R$, and a function $e$ from $\{k \in \mathbb N : k < n\}$ to $S$ that takes every element of $S$ as its value at exactly one $k$, the sum of $f$ over $S$ is $\sum_{i \in S} f(i) := s_n$, where $s_0 := 0$ and $s_{k + 1} := s_k + f(e(k))$ for $k < n$, by recursion on $k$.

Finite sum in ZFC {tags}`math, set theory`
: For a {term}`finite set <Finite set in ZFC>` $s$, a {term}`function <Function in ZFC>` $f : s \to R$ to a {term}`commutative ring <Commutative ring in ZFC>` $R$ and a {term}`bijection <Bijection in ZFC>` $e : n \to s$, the sum of $f$ over $s$ along $e$ is $\sum_{x \in s} f(x) := \sum_{i < n} g(i)$, for the function $g : \mathbb N \to R$ with $g(i) = f(e(i))$ for every $i < n$ and $g(i) = 0$ for every $i \ge n$ ({term}`sum below a natural number <Sum below a natural number in ZFC>`, {term}`order on ℕ <Natural number order in ZFC>`).

Finite type in Lean {tags}`math, linear algebra, type theory`
: For a type $\alpha$, an instance of the class `Fintype α` provides a {term}`finite set <Finite set in Lean>` `elems : Finset α`, which Mathlib writes `Finset.univ`, and a proof `complete : ∀ x, x ∈ elems` that every element of $\alpha$ is in it.

Floor {tags}`math, real analysis`
: For a {term}`real number` $x$, the floor $\lfloor x \rfloor$ of $x$ is the {term}`integer` $k$ with $k \le x < k + 1$.

Floor ring in Lean {tags}`math, type theory`
: For a {term}`commutative ring <Commutative ring in Lean>` $\alpha$ with a {term}`linear order <Linear order in Lean>`, an instance of the class `FloorRing α` provides functions `floor, ceil : α → ℤ`, written $\lfloor a\rfloor$ and $\lceil a\rceil$ (Mathlib's `Int.floor` and `Int.ceil`), with the laws $z \le \lfloor a\rfloor \leftrightarrow \mathtt{intCast}\,z \le a$ and $\lceil a\rceil \le z \leftrightarrow a \le \mathtt{intCast}\,z$ for every $a : \alpha$ and every {term}`integer <Integer in Lean>` $z$ ({term}`logical equivalence <Logical equivalence in Lean>`, {term}`integer order <Integer order in Lean>`).

Formalization {tags}`math, logic`
: (Of an {term}`abstract theory`) {term}`constructions <Construction>`, in one {term}`foundation`, of objects which meet all of the theory's {term}`characterizations <Characterization>`. 

Formula in ZFC {tags}`math, logic, set theory`
: The formulas of ZFC are the strings of symbols built by these rules: $x \in y$ is a formula for all variables $x$ and $y$; and for all formulas $\varphi$ and $\psi$ and every variable $x$, $\lnot\varphi$, $(\varphi \land \psi)$ and $\exists x\,\varphi$ are formulas.

Foundation {tags}`math, logic`
: A list of {term}`primitive <Primitive>` terms and {term}`assumptions <Assumption>`, none of them proved from anything further, from which mathematical objects are constructed. 

Foundation-agnostic {tags}`math, logic`
: (Of an {term}`interface`) at least two {term}`foundations <Foundation>` can each give a meaning to every one of its terms and a proof to every one of its propositions. 

Full column rank {tags}`math, linear algebra`
: A {term}`matrix` $A \in \mathbb R^{m \times n}$ has full column rank when $\operatorname{rank} A = n$ ({term}`rank`).

Full row rank {tags}`math, linear algebra`
: A {term}`matrix` $A \in \mathbb R^{m \times n}$ has full row rank when $\operatorname{rank} A = m$ ({term}`rank`).

Function {tags}`math`
: A function $f : A \to B$ from a {term}`set <Set>` $A$ to a set $B$, also called a function on $A$, gives for each element $a$ of $A$ exactly one element $f(a)$ of $B$, its value at $a$.

Function set {tags}`math`
: For {term}`sets <Set>` $A$ and $B$, a function set from $A$ to $B$ is a set $B^A$ whose elements are exactly the {term}`functions <Function>` $A \to B$.

Function in ZFC {tags}`math, set theory`
: A function $f : A \to B$ from a {term}`set <Set in ZFC>` $A$ to a set $B$, also called a function on $A$, is a {term}`relation <Relation in ZFC>` $f$ from $A$ to $B$ such that, for every $a \in A$, exactly one $b$ has $(a, b) \in f$; that $b$ is written $f(a)$, the value of $f$ at $a$ ({term}`unique existence <Unique existence in ZFC>`).

Function set in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $A$ and $B$, $B^A := \{f \in \mathcal P(A \times B) : f \text{ is a function } A \to B\}$ ({term}`power set <Power set in ZFC>`, {term}`Cartesian product <Cartesian product in ZFC>`, {term}`function <Function in ZFC>`, {term}`set-builder notation <Set-builder notation in ZFC>`).

Gaussian density {tags}`math, probability theory, kalman filtering`
: For a {term}`positive definite matrix` $P \in \mathbb R^{n \times n}$ and $m \in \mathbb R^n$, the Gaussian density with mean $m$ and covariance $P$ is the function on $\mathbb R^n$ with $G(x; m, P) := \frac{1}{\sqrt{\det(2 \pi P)}} \exp\!\big( -\tfrac12 (x - m)^\top P^{-1} (x - m) \big)$ ({term}`exponential function`, {term}`determinant`, {term}`pi`, {term}`square root`, {term}`bilinear form`, {term}`inverse matrix`).

Gaussian random vector {tags}`math, probability theory, kalman filtering`
: For a {term}`positive definite matrix` $P \in \mathbb R^{n \times n}$ and $m \in \mathbb R^n$, a {term}`random vector` $X$ in $\mathbb R^n$ is Gaussian with mean $m$ and covariance $P$, written $X \sim N(m, P)$, when it has the {term}`density <Density of a random vector>` $G(\cdot \, ; m, P)$ ({term}`Gaussian density`).

Generated sigma-algebra {tags}`math, measure theory`
: For a set $\mathcal C$ of {term}`subsets <Subset>` of a {term}`set <Set>` $\Omega$, the σ-algebra on $\Omega$ generated by $\mathcal C$ is the set $\sigma(\mathcal C)$ of the subsets $A$ of $\Omega$ with $A \in \mathcal A$ for every {term}`σ-algebra <Sigma-algebra>` $\mathcal A$ on $\Omega$ that contains every element of $\mathcal C$.

Genus–differentia definition {tags}`math, logic`
: (Of a term) an {term}`intensional definition` whose requirements are to belong to a broader category, the genus, and to have a property, the differentia, that sets the members of the category labeled by the term apart from the rest of the genus.

Gradient {tags}`math, real analysis`
: For an {term}`open set` $U$ of $\mathbb R^n$ ({term}`Euclidean space`), a function $f : U \to \mathbb R$ and a point $x \in U$ at which every {term}`partial derivative` of $f$ exists, the gradient of $f$ at $x$ is the point $\nabla f(x) := \big(\frac{\partial f}{\partial x_1}(x), \ldots, \frac{\partial f}{\partial x_n}(x)\big)$ of $\mathbb R^n$.

Gram matrix {tags}`math, linear algebra`
: For elements $v_1, \ldots, v_k$ of a {term}`real vector space` with a {term}`semi-inner product`, their Gram matrix is the $k \times k$ {term}`matrix` $G$ with entries $G_{ij} := \langle v_i, v_j \rangle$.

Greatest common divisor in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, `Nat.gcd m n`, written $\gcd\,m\,n$, is `if m = zero then n else gcd (n % m) m`, using {term}`if-then-else <If-then-else in Lean>` and the {term}`remainder <Natural number remainder in Lean>`. It is defined by structural recursion on a bound for $m$ (Lean's `WellFounded.Nat.fix`), as the remainder is.

Greatest integer with a property in Lean {tags}`math, number systems, type theory`
: For a predicate $P$ on the {term}`integers <Integer in Lean>` that is a {term}`decidable proposition <Decidable proposition in Lean>` at each integer, an integer $b$ with $z \le b$ for every $z$ with $P\,z$ ({term}`integer order <Integer order in Lean>`), and a proof that $P$ holds at some integer ({term}`existential quantifier <Existential quantifier in Lean>`), `Int.greatestOfBdd b _ _` is the element of the {term}`subtype <Subtype in Lean>` `{m : ℤ // P m ∧ ∀ z, P z → z ≤ m}` ({term}`conjunction <Conjunction in Lean>`) whose value is $-m$ ({term}`integer negation <Integer negation in Lean>`), for $m$ the {term}`least integer <Least integer with a property in Lean>` at which $z \mapsto P\,(-z)$ holds, found above $-b$.

Greatest lower bound {tags}`math`
: For a {term}`subset` $S$ of a set with a {term}`partial order` $\le$, a greatest lower bound of $S$ is a {term}`lower bound` $u$ of $S$ with $v \le u$ for every lower bound $v$ of $S$.

Greatest lower bound in Lean {tags}`math, type theory`
: In a {term}`partial order <Partial order in Lean>`, $a$ is a greatest lower bound of a {term}`set <Set in Lean>` $s$, `IsGLB s a`, when $a \in$ `lowerBounds s` and $a \in$ `upperBounds (lowerBounds s)` ({term}`lower bounds <Lower bounds in Lean>`, {term}`upper bounds <Upper bounds in Lean>`, {term}`conjunction <Conjunction in Lean>`).

Half-open interval {tags}`math, real analysis`
: For {term}`real numbers <Real number>` $a$ and $b$, the half-open intervals from $a$ to $b$ are $[a, b) := \{t \in \mathbb R : a \le t < b\}$ and, with $<$ and $\le$ exchanged, $(a, b]$.

Higher derivative {tags}`math, real analysis`
: For a {term}`subset` $D$ of $\mathbb R$, a function $f : D \to \mathbb R$ and a {term}`natural number` $n$, the $n$-th derivative $f^{(n)}$ of $f$ is defined by recursion on $n$: $f^{(0)} := f$, and $f^{(n + 1)} := (f^{(n)})'$ when $f^{(n)}$ is a {term}`differentiable function` ({term}`derivative`); $f$ is $n$ times differentiable when it has an $n$-th derivative.

Identically distributed random vectors {tags}`math, probability theory`
: {term}`Random vectors <Random vector>` in $\mathbb R^n$, on one or on several {term}`probability spaces <Probability space>`, are identically distributed when they have the same {term}`distribution <Distribution of a random vector>`.

Identity matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, the identity matrix $I_n$ is the $n \times n$ {term}`matrix` with entries $(I_n)_{ij} := \delta_{ij}$ ({term}`Kronecker delta`).

If-then-else in Lean {tags}`math, lean-lang, type theory`
: For a {term}`decidable proposition <Decidable proposition in Lean>` $c$ and $a, b : \alpha$, `if c then a else b` (Lean's `ite c a b`) is `dite c (fun _ ↦ a) (fun _ ↦ b)`, the {term}`dependent if-then-else <Dependent if-then-else in Lean>` with two constant functions.

Image {tags}`math`
: For a function $f$ from a {term}`set <Set>` $A$ to a set $B$ and a {term}`subset` $S$ of $A$, the image of $S$ under $f$ is $f[S] := \{b \in B : b = f(a) \text{ for some } a \in S\}$.

Image in Lean {tags}`math, type theory`
: For a function $f : \alpha \to \beta$ and a {term}`set <Set in Lean>` $s$ of elements of $\alpha$, the image is `f '' s := {b | ∃ a, a ∈ s ∧ f a = b}` ({term}`existential quantifier <Existential quantifier in Lean>`, {term}`conjunction <Conjunction in Lean>`, {term}`equality <Equality in Lean>`).

Image in ZFC {tags}`math, set theory`
: For a {term}`function <Function in ZFC>` $f : A \to B$ and a {term}`subset <Subset in ZFC>` $S$ of $A$, $f[S] := \{b \in B : b = f(a) \text{ for some } a \in S\}$ ({term}`set-builder notation <Set-builder notation in ZFC>`).

Image measure {tags}`math, measure theory`
: For {term}`measurable spaces <Measurable space>` $(\Omega, \mathcal F)$ and $(\Lambda, \mathcal G)$, a {term}`measure` $\mu$ on $\mathcal F$ and a function $T : \Omega \to \Lambda$ with $T^{-1}[B] \in \mathcal F$ for every $B \in \mathcal G$ ({term}`preimage`), the image measure of $\mu$ under $T$ is the function $T_*\mu$ on $\mathcal G$ with $(T_*\mu)(B) := \mu\big(T^{-1}[B]\big)$.

Implication in ZFC {tags}`math, logic, set theory`
: For {term}`formulas <Formula in ZFC>` $\varphi$ and $\psi$, $\varphi \to \psi :\Leftrightarrow \lnot(\varphi \land \lnot\psi)$, read "if $\varphi$, then $\psi$".

Implicit definition {tags}`math, logic`
: (Of several terms) a list of statements that use the terms, taken together as requirements on their meanings.

Impredicative definition {tags}`math, logic`
: (Of a term) a definition whose requirements refer to every member of a collection that contains the object being defined.

Increasing sequence {tags}`math, real analysis`
: A {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` is increasing when $a_n \le a_{n + 1}$ for every $n \in \mathbb N$.

Indefinite description in Lean {tags}`math, lean-lang, logic, type theory`
: For a predicate $p$ on a type $\alpha$ and a proof $h$ of the {term}`existential quantifier <Existential quantifier in Lean>` $\exists x, p\,x$, `Classical.indefiniteDescription p h` is `Classical.choice _`, the element of the {term}`subtype <Subtype in Lean>` `{x // p x}` that the axiom of choice picks, given a proof `_` that the subtype is a {term}`nonempty type <Nonempty type in Lean>`.

Independent events {tags}`math, probability theory`
: A {term}`family` $(A_i)_{i \in I}$ of events of a {term}`probability space` is independent when $\mu(A_{i_1} \cap \cdots \cap A_{i_k}) = \mu(A_{i_1}) \cdots \mu(A_{i_k})$ for all finitely many different $i_1, \ldots, i_k \in I$ ({term}`finite product`).

Independent family of random vectors {tags}`math, probability theory`
: A {term}`family` $(X_i)_{i \in I}$ of {term}`random vectors <Random vector>` on a {term}`probability space`, with $X_i$ in $\mathbb R^{n_i}$, is independent when $\mu\big(X_{i_1}^{-1}[B_1] \cap \cdots \cap X_{i_k}^{-1}[B_k]\big) = \mu\big(X_{i_1}^{-1}[B_1]\big) \cdots \mu\big(X_{i_k}^{-1}[B_k]\big)$ for all finitely many different $i_1, \ldots, i_k \in I$ and all {term}`Borel sets <Borel set of Euclidean space>` $B_j$ of $\mathbb R^{n_{i_j}}$ ({term}`preimage`, {term}`finite product`).

Independent functions {tags}`math, probability theory`
: For a {term}`probability measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$, two {term}`measurable functions <Measurable function>` $X, Y : \Omega \to \mathbb R$ are independent when $\mu\big(X^{-1}[A] \cap Y^{-1}[B]\big) = \mu\big(X^{-1}[A]\big) \cdot \mu\big(Y^{-1}[B]\big)$ for all {term}`Borel sets <Borel set>` $A$ and $B$ ({term}`preimage`, {term}`intersection`).

Independent random vectors {tags}`math, probability theory`
: {term}`Random vectors <Random vector>` $X$ in $\mathbb R^n$ and $Y$ in $\mathbb R^m$ on a probability space with {term}`probability measure` $\mu$ are independent when $\mu\big(X^{-1}[A] \cap Y^{-1}[B]\big) = \mu\big(X^{-1}[A]\big) \cdot \mu\big(Y^{-1}[B]\big)$ for every {term}`Borel set <Borel set of Euclidean space>` $A$ of $\mathbb R^n$ and $B$ of $\mathbb R^m$ ({term}`preimage`, {term}`intersection`).

Indexed union {tags}`math`
: For a {term}`family` $(A_i)_{i \in I}$ of {term}`subsets <Subset>` of a {term}`set <Set>` $X$, the union of the family is $\bigcup_{i \in I} A_i := \{x \in X : x \in A_i \text{ for some } i \in I\}$.

Indexed union in Lean {tags}`math, type theory`
: For a family $s : \iota \to$ `Set α` of {term}`sets <Set in Lean>`, the indexed union `⋃ i, s i` (Mathlib's `Set.iUnion s`) is the set whose elements are the $x : \alpha$ with $x \in s\,i$ for some $i : \iota$ (an {term}`existential quantifier <Existential quantifier in Lean>`).

Indexed union in ZFC {tags}`math, set theory`
: For a {term}`function <Function in ZFC>` $A : I \to \mathcal P(X)$, written $(A_i)_{i \in I}$, $\bigcup_{i \in I} A_i := \bigcup \operatorname{ran} A$ ({term}`union set <Union set in ZFC>`, {term}`range <Range in ZFC>`, {term}`power set <Power set in ZFC>`).

Indicator function {tags}`math, measure theory`
: For a {term}`subset` $A$ of a {term}`set <Set>` $\Omega$, the indicator function of $A$ is the function $1_A : \Omega \to \mathbb R$ with $1_A(\omega) := \begin{cases} 1 & \text{if } \omega \in A, \\ 0 & \text{otherwise} \end{cases}$ ({term}`definition by cases`).

Inductive set in ZFC {tags}`math, number systems, set theory`
: A {term}`set <Set in ZFC>` $I$ is inductive when $\emptyset \in I$ and $S(x) \in I$ for every $x \in I$ ({term}`empty set <Empty set in ZFC>`, {term}`successor <Successor in ZFC>`).

Inequality in Lean {tags}`math, lean-lang, logic, type theory`
: For a type $\alpha$ and $a, b : \alpha$, $a \ne b$ (Lean's `Ne a b`) is $\lnot(a = b)$, the {term}`negation <Negation in Lean>` of the {term}`equality <Equality in Lean>` $a = b$.

Infimum {tags}`math, real analysis`
: For a {term}`nonempty <Nonempty set>` {term}`subset` $S$ of $\mathbb R$ that is {term}`bounded below`, the infimum $\inf S$ of $S$ is its {term}`greatest lower bound`.

Infinite sum of extended nonnegative reals {tags}`math, number systems`
: For a family $(x_n)_{n \in \mathbb N}$ of {term}`extended nonnegative real numbers <Extended nonnegative real number>`, the infinite sum $\sum_{n \in \mathbb N} x_n$ is the {term}`least upper bound`, for the {term}`order <Extended nonnegative real order>` of $[0, \infty]$, of the {term}`range` of the partial sums $(s_N)_{N \in \mathbb N}$, where $s_0 := 0$ and $s_{N + 1} := s_N + x_N$ ({term}`addition <Extended nonnegative real addition>`), by recursion on $N$.

Innovation {tags}`math, kalman filtering`
: For a measurement $z$ of a state $x'$ by $z = H x' + v$ and a prediction $\hat x'_-$ of $x'$, the innovation is $z - H \hat x'_-$, the difference between the measurement and the measurement that the prediction expects ({term}`vector difference`, {term}`matrix-vector product`).

Integer {tags}`math, real analysis`
: The integers are the elements of $\mathbb Z := \{x \in \mathbb R : x = a - b \text{ for some } a, b \in \mathbb N\}$, the differences of {term}`natural numbers as real numbers <Natural number as a real number>` ({term}`subtraction`).

Integer absolute value in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $a$, the {term}`natural number <Natural number in Lean>` `Int.natAbs a` is defined by cases on $a$: `natAbs (ofNat m) := m` and `natAbs (negSucc m) := succ m`.

Integer addition in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a + b$ (Lean's `Int.add`) is defined by cases on both, using {term}`natural number addition <Natural number addition in Lean>` and the {term}`difference of naturals <Integer difference of naturals in Lean>`: `ofNat m + ofNat n := ofNat (m + n)`, `ofNat m + negSucc n := subNatNat m (succ n)`, `negSucc m + ofNat n := subNatNat n (succ m)`, and `negSucc m + negSucc n := negSucc (succ (m + n))`.

Integer addition in ZFC {tags}`math, number systems, set theory`
: Addition on $\mathbb Z$ is the {term}`binary operation <Binary operation in ZFC>` $+$ on the {term}`integers <Integer in ZFC>` with $[a, b] + [c, d] := [a + c, b + d]$ for all $a, b, c, d \in \mathbb N$ ({term}`addition on ℕ <Natural number addition in ZFC>`).

Integer commutative ring in Lean {tags}`math, number systems, type theory`
: The instance `Int.instCommRing` of the {term}`commutative ring <Commutative ring in Lean>` class on the {term}`integers <Integer in Lean>` takes $0$ and $1$ ({term}`integer zero and one <Integer zero and one in Lean>`), $+$ ({term}`integer addition <Integer addition in Lean>`), $\cdot$ ({term}`integer multiplication <Integer multiplication in Lean>`), $-a$ ({term}`integer negation <Integer negation in Lean>`) and $a - b$ ({term}`integer subtraction <Integer subtraction in Lean>`) from `Int`. Its scalar multiple `nsmul n a` is `ofNat n · a`, its `zsmul m a` is $m \cdot a$, its power `npow n a` is the {term}`integer power <Integer power in Lean>` $a^n$, its `natCast` is `ofNat`, and its `intCast z` is $z$.

Integer decidable equality in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, `Int.decEq a b : Decidable (a = b)` is defined by cases on both: for `ofNat m` and `ofNat n`, and for `negSucc m` and `negSucc n`, it is `isTrue _` or `isFalse _` according to the {term}`natural number decidable equality <Natural number decidable equality in Lean>` `Nat.decEq m n`, and for `ofNat` and `negSucc` in either order it is `isFalse _`. These are {term}`decisions from proofs <Decision from a proof in Lean>` and {term}`from disproofs <Decision from a disproof in Lean>` of the {term}`equality <Equality in Lean>` $a = b$, which make it a {term}`decidable proposition <Decidable proposition in Lean>`.

Integer decidable nonnegativity in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $a$, `Int.decNonneg a : Decidable (NonNeg a)` is defined by cases on $a$: on `ofNat n` it is `isTrue (NonNeg.mk n)`, a {term}`decision from a proof <Decision from a proof in Lean>`, and on `negSucc n` it is `isFalse _`, a {term}`decision from a disproof <Decision from a disproof in Lean>`, where `_` is a proof that `negSucc n` is not {term}`nonnegative <Integer nonnegativity in Lean>`.

Integer decidable order in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, `Int.decLe a b : Decidable (a ≤ b)` is `decNonneg (b − a)`, the {term}`decision of nonnegativity <Integer decidable nonnegativity in Lean>` of the {term}`difference <Integer subtraction in Lean>` $b - a$. It decides the {term}`integer order <Integer order in Lean>` $a \le b$, which is `NonNeg (b − a)`, and makes it a {term}`decidable proposition <Decidable proposition in Lean>`.

Integer decidable strict order in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, `Int.decLt a b : Decidable (a < b)` is `decNonneg (b − (a + 1))`, the {term}`decision of nonnegativity <Integer decidable nonnegativity in Lean>` of $b - (a + 1)$, using {term}`integer subtraction <Integer subtraction in Lean>`, {term}`integer addition <Integer addition in Lean>` and the {term}`integer one <Integer zero and one in Lean>`. It decides the {term}`integer strict order <Integer strict order in Lean>` $a < b$, which is $a + 1 \le b$, and makes it a {term}`decidable proposition <Decidable proposition in Lean>`.

Integer difference of naturals in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, the {term}`integer <Integer in Lean>` `Int.subNatNat m n` is defined by cases on the truncated {term}`difference <Natural number subtraction in Lean>` $n - m$: if $n - m = \mathrm{zero}$, it is `ofNat (m − n)`, and if $n - m = \mathrm{succ}\,k$, it is `negSucc k`.

Integer divisibility in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a \mid b$ is the {term}`existential quantifier <Existential quantifier in Lean>` $\exists c, b = a \cdot c$, using {term}`integer multiplication <Integer multiplication in Lean>`.

Integer division in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a / b$ (Lean's `Int.ediv`) is defined by cases on both, using {term}`natural number division <Natural number division in Lean>`, {term}`integer negation <Integer negation in Lean>` and the {term}`integer zero <Integer zero and one in Lean>`: `ofNat m / ofNat n := ofNat (m / n)`, `ofNat m / negSucc n := −ofNat (m / succ n)`, `negSucc m / ofNat zero := 0`, `negSucc m / ofNat (succ n) := negSucc (m / succ n)`, and `negSucc m / negSucc n := ofNat (succ (m / succ n))`.

Integer in Lean {tags}`math, number systems, type theory`
: The type `Int`, written $\mathbb Z$, is the inductive type with the constructors `ofNat : ℕ → ℤ` and `negSucc : ℕ → ℤ`, which take a {term}`natural number <Natural number in Lean>`. The kernel adds the recursor `Int.rec`, with `Int.rec f g (ofNat n) ≡ f n` and `Int.rec f g (negSucc n) ≡ g n`.

Integer in ZFC {tags}`math, number systems, set theory`
: The set of the integers is the {term}`quotient <Quotient in ZFC>` $\mathbb Z := (\mathbb N \times \mathbb N)/{\sim}$ by the {term}`integer pair relation <Integer pair relation in ZFC>` $\sim$, and $[a, b]$ denotes the class of $(a, b)$.

Integer linear order in Lean {tags}`math, number systems, type theory`
: The instance `Int.instLinearOrder` of the {term}`linear order <Linear order in Lean>` class on the {term}`integers <Integer in Lean>` takes $\le$ from `Int.le` ({term}`integer order <Integer order in Lean>`) and $<$ from `Int.lt` ({term}`integer strict order <Integer strict order in Lean>`). It decides them with `Int.decLe` ({term}`integer decidable order <Integer decidable order in Lean>`) and `Int.decLt` ({term}`integer decidable strict order <Integer decidable strict order in Lean>`) and equality with `Int.decEq` ({term}`integer decidable equality <Integer decidable equality in Lean>`), and keeps the class's defaults for `min`, `max` and `compare`.

Integer multiplication in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a \cdot b$ (Lean's `Int.mul`) is defined by cases on both, using {term}`natural number multiplication <Natural number multiplication in Lean>` and the {term}`negation of a natural number <Negation of a natural number in Lean>`: `ofNat m · ofNat n := ofNat (m · n)`, `ofNat m · negSucc n := negOfNat (m · succ n)`, `negSucc m · ofNat n := negOfNat (succ m · n)`, and `negSucc m · negSucc n := ofNat (succ m · succ n)`.

Integer multiplication in ZFC {tags}`math, number systems, set theory`
: Multiplication on $\mathbb Z$ is the {term}`binary operation <Binary operation in ZFC>` $\cdot$ on the {term}`integers <Integer in ZFC>` with $[a, b] \cdot [c, d] := [ac + bd, ad + bc]$ for all $a, b, c, d \in \mathbb N$ ({term}`addition <Natural number addition in ZFC>` and {term}`multiplication <Natural number multiplication in ZFC>` on ℕ).

Integer negation in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $a$, $-a$ (Lean's `Int.neg`) is defined by cases on $a$: $-(\mathtt{ofNat}\,n) :=$ `negOfNat n`, the {term}`negation of the natural number <Negation of a natural number in Lean>` $n$, and $-(\mathtt{negSucc}\,n) := \mathtt{ofNat}\,(\mathrm{succ}\,n)$.

Integer negation in ZFC {tags}`math, number systems, set theory`
: Negation on $\mathbb Z$ is the {term}`function <Function in ZFC>` $- : \mathbb Z \to \mathbb Z$ with $-[a, b] := [b, a]$ for all $a, b \in \mathbb N$ ({term}`integer <Integer in ZFC>`).

Integer nonnegativity in Lean {tags}`math, number systems, type theory`
: `Int.NonNeg` is the inductive predicate on {term}`integers <Integer in Lean>` with the single constructor `NonNeg.mk (n : ℕ) : NonNeg (ofNat n)`. The kernel adds the recursor `NonNeg.rec`.

Integer order in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a \le b$ (Lean's `Int.le`) is `NonNeg (b − a)`, using {term}`nonnegativity <Integer nonnegativity in Lean>` and {term}`integer subtraction <Integer subtraction in Lean>`.

Integer order in ZFC {tags}`math, number systems, set theory`
: For {term}`integers <Integer in ZFC>` $[a, b]$ and $[c, d]$, $[a, b] < [c, d] :\Leftrightarrow a + d < c + b$ ({term}`order on ℕ <Natural number order in ZFC>`, {term}`addition on ℕ <Natural number addition in ZFC>`).

Integer pair relation in ZFC {tags}`math, number systems, set theory`
: The integer pair relation is the {term}`relation <Relation in ZFC>` $\sim$ on $\mathbb N \times \mathbb N$ with $(a, b) \sim (c, d) :\Leftrightarrow a + d = c + b$ ({term}`addition <Natural number addition in ZFC>`).

Integer power in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $a$ and a {term}`natural number <Natural number in Lean>` $n$, $a^n$ (Lean's `Int.pow`) is defined by cases on $a$, using the {term}`natural number power <Natural number power in Lean>`: $(\mathtt{ofNat}\,m)^n := \mathtt{ofNat}\,(m^n)$, and $(\mathtt{negSucc}\,a')^n$ is `ofNat (natAbs (negSucc a') ^ n)` if $n \% 2 = \mathrm{zero}$, and its {term}`negation <Integer negation in Lean>` otherwise. The condition uses the {term}`remainder <Natural number remainder in Lean>`, {term}`if-then-else <If-then-else in Lean>` decided by {term}`natural number decidable equality <Natural number decidable equality in Lean>`, and the {term}`absolute value <Integer absolute value in Lean>`.

Integer remainder in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a \% b$ (Lean's `Int.emod`) is defined by cases on $a$: `ofNat m % b := ofNat (m % natAbs b)` and `negSucc m % b := subNatNat (natAbs b) (succ (m % natAbs b))`, with the {term}`natural number remainder <Natural number remainder in Lean>`, the {term}`integer absolute value <Integer absolute value in Lean>` and the {term}`integer difference of naturals <Integer difference of naturals in Lean>`.

Integer strict order in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a < b$ (Lean's `Int.lt`) is $a + 1 \le b$, using {term}`integer addition <Integer addition in Lean>`, the {term}`integer one <Integer zero and one in Lean>` and the {term}`integer order <Integer order in Lean>`.

Integer subtraction in Lean {tags}`math, number systems, type theory`
: For {term}`integers <Integer in Lean>` $a$ and $b$, $a - b$ (Lean's `Int.sub`) is $a + -b$, using {term}`integer addition <Integer addition in Lean>` and {term}`integer negation <Integer negation in Lean>`.

Integer to natural number in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $a$, `Int.toNat a` is the {term}`natural number <Natural number in Lean>` defined by cases on $a$: `toNat (ofNat n) := n` and `toNat (negSucc n) := zero`.

Integer to rational in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $z$, `Rat.ofInt z` is the {term}`rational number <Rational number in Lean>` $\langle z, 1\rangle$.

Integer zero and one in Lean {tags}`math, number systems, type theory`
: A numeral $n$, read as an {term}`integer <Integer in Lean>`, is `ofNat n` (Lean's instance `instOfNat`), for the {term}`natural number <Natural number in Lean>` that $n$ denotes. This gives the integers $0 =$ `ofNat zero` and $1 =$ `ofNat (succ zero)`.

Integrable function {tags}`math, measure theory`
: For a {term}`measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$, a {term}`measurable function` $X : \Omega \to \mathbb R$ is integrable when the function $|X| : \omega \mapsto |X(\omega)|$ ({term}`absolute value`) has $\int |X| \, d\mu < \infty$ ({term}`Lebesgue integral`, {term}`order <Extended nonnegative real order>`).

Integral of a simple function {tags}`math, measure theory`
: For a {term}`measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$ and a {term}`simple function` $s$ with $0 \le s(\omega)$ for every $\omega$, the integral of $s$ is defined by cases ({term}`definition by cases`): $\int s \, d\mu := \begin{cases} \infty & \text{if } \mu\big(s^{-1}[\{a\}]\big) = \infty \text{ for some } a \in \operatorname{ran} s \text{ with } a > 0, \\ \sum_{a \in \operatorname{ran} s, \, a > 0} a \cdot \mu\big(s^{-1}[\{a\}]\big) & \text{otherwise,} \end{cases}$ a sum in $\mathbb R$ ({term}`finite sum`, {term}`range`, {term}`preimage`, {term}`singleton`, {term}`extended nonnegative real number`).

Integral of an integrable function {tags}`math, measure theory`
: For a {term}`measure` $\mu$ and an {term}`integrable function` $X$, the integral of $X$ is the real number $\int X \, d\mu := \int X^+ \, d\mu - \int X^- \, d\mu$ ({term}`positive part`, {term}`negative part`, {term}`Lebesgue integral`).

Integral over a set {tags}`math, measure theory`
: For a {term}`measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$, a set $A \in \mathcal F$, and a function $f$ on $\Omega$ with values in $[0, \infty]$, or an {term}`integrable function` $f$, the integral of $f$ over $A$ is $\int_A f \, d\mu := \int f \cdot 1_A \, d\mu$ ({term}`indicator function`, {term}`Lebesgue integral`, {term}`integral of an integrable function`); for {term}`Lebesgue measure` on $\mathbb R$ it is also written $\int_a^b f(t) \, dt$ when $A$ is the {term}`closed interval` $[a, b]$, and $\int_a^\infty f(t) \, dt$ when $A = [a, \infty)$.

Intensional definition {tags}`math, kinesiology, logic`
: A {term}`definition` whose {term}`definiens` consists of a rule or set of requirements which are necessary and sufficient to be in the category labeled by the {term}`definiendum`.

Interface {tags}`math, logic`
: (Of a body of mathematics) the terms and propositions which it uses without defining or proving them. 

Intersection {tags}`math`
: For {term}`subsets <Subset>` $A$ and $B$ of a {term}`set <Set>` $X$, the intersection of $A$ and $B$ is $A \cap B := \{x \in X : x \in A \text{ and } x \in B\}$.

Intersection in Lean {tags}`math, type theory`
: For {term}`sets <Set in Lean>` $s$ and $t$ of elements of $\alpha$, $s \cap t :=$ `{x | x ∈ s ∧ x ∈ t}`, with {term}`conjunction <Conjunction in Lean>`.

Intersection in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $A$ and $B$, $A \cap B := \{x \in A : x \in B\}$ ({term}`set-builder notation <Set-builder notation in ZFC>`).

Interval {tags}`math, real analysis`
: An interval is a {term}`subset` $I$ of $\mathbb R$ that contains every {term}`real number` between two of its elements: if $r, s \in I$ and $r \le t \le s$, then $t \in I$.

Inverse function {tags}`math, real analysis`
: For {term}`sets <Set>` $A$ and $B$ and a {term}`function` $f : A \to B$ that takes each element of $B$ as its value at exactly one element of $A$, the inverse function of $f$ is the function $f^{-1} : B \to A$ whose value at $b \in B$ is the $a \in A$ with $f(a) = b$.

Inverse matrix {tags}`math, linear algebra`
: For an {term}`invertible <Invertible matrix>` $n \times n$ {term}`matrix` $A$, the inverse of $A$ is the $n \times n$ matrix $A^{-1}$ with $A A^{-1} = I_n$ and $A^{-1} A = I_n$ ({term}`matrix multiplication`, {term}`identity matrix`).

Inverse square root {tags}`math, linear algebra`
: For a {term}`positive definite matrix` $R$, the inverse square root of $R$ is $R^{-1/2} := (R^{1/2})^{-1}$, the {term}`inverse <Inverse matrix>` of its {term}`square root <Matrix square root>`.

Invertible matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $A$ is invertible when some $n \times n$ matrix $B$ has $A B = I_n$ and $B A = I_n$ ({term}`matrix multiplication`, {term}`identity matrix`).

Justificational edge {tags}`math, logic`
: An edge of a {term}`dependency graph` from a node to a {term}`theorem node` whose proposition the first node relies on. 

Kronecker delta {tags}`math, linear algebra`
: For {term}`natural numbers <Natural number>` $i$ and $j$, the Kronecker delta is the real number $\delta_{ij} := \begin{cases} 1 & \text{if } i = j, \\ 0 & \text{otherwise} \end{cases}$ ({term}`definition by cases`).

Lambda-system {tags}`math, measure theory`
: For a {term}`set <Set>` $\Omega$, a λ-system on $\Omega$ is a set $\mathcal L$ of {term}`subsets <Subset>` of $\Omega$ such that $\Omega \in \mathcal L$; $B \setminus A \in \mathcal L$ for all $A, B \in \mathcal L$ with $A \subseteq B$ ({term}`difference`); and $\bigcup_{n \in \mathbb N} A_n \in \mathcal L$ for every {term}`family` $(A_n)_{n \in \mathbb N}$ of elements of $\mathcal L$ with $A_n \subseteq A_{n + 1}$ for every $n$ ({term}`indexed union`).

Lattice absolute value in Lean {tags}`math, type theory`
: On the {term}`rational numbers <Rational number in Lean>`, $\mathrm{abs}\,a := a \sqcup -a$ (Mathlib's $|a|$), where $\sqcup$ is the join of the {term}`lattice of a linear order <Lattice of a linear order in Lean>` for the {term}`rational linear order <Rational linear order in Lean>`, and $-a$ is the {term}`rational negation <Rational negation in Lean>`.

Lattice in Lean {tags}`math, type theory`
: For a type $\alpha$, an instance of the class `Lattice α` is a {term}`partial order <Partial order in Lean>` on $\alpha$ together with functions $\sqcup$ (join) and $\sqcap$ (meet), with these laws, for all $a, b, c : \alpha$: $a \le a \sqcup b$; $b \le a \sqcup b$; $a \le c \to b \le c \to a \sqcup b \le c$; $a \sqcap b \le a$; $a \sqcap b \le b$; and $a \le b \to a \le c \to a \le b \sqcap c$.

Lattice of a linear order in Lean {tags}`math, type theory`
: The instance `LinearOrder.toLattice` makes every {term}`linear order <Linear order in Lean>` a {term}`lattice <Lattice in Lean>` whose join $a \sqcup b$ is $\max a\,b$ and whose meet $a \sqcap b$ is $\min a\,b$.

Least integer with a property in Lean {tags}`math, number systems, type theory`
: For a predicate $P$ on the {term}`integers <Integer in Lean>` that is a {term}`decidable proposition <Decidable proposition in Lean>` at each integer, an integer $b$ with $b \le z$ for every $z$ with $P\,z$ ({term}`integer order <Integer order in Lean>`), and a proof that $P$ holds at some integer ({term}`existential quantifier <Existential quantifier in Lean>`), `Int.leastOfBdd b _ _` is the element of the {term}`subtype <Subtype in Lean>` `{m : ℤ // P m ∧ ∀ z, P z → m ≤ z}` ({term}`conjunction <Conjunction in Lean>`) whose value is $b + \mathtt{ofNat}\,n$ ({term}`integer addition <Integer addition in Lean>`), for the {term}`least natural number <Least natural number with a property in Lean>` $n$ with $P\,(b + \mathtt{ofNat}\,n)$.

Least natural number with a property in Lean {tags}`math, number systems, type theory`
: For a predicate $p$ on the {term}`natural numbers <Natural number in Lean>` that is a {term}`decidable proposition <Decidable proposition in Lean>` at each number, and a proof $h$ of $\exists n, p\,n$ ({term}`existential quantifier <Existential quantifier in Lean>`), `Nat.find h` is the `val` field of `Nat.findX h`, the element of the {term}`subtype <Subtype in Lean>` `{n // p n ∧ ∀ m < n, ¬p m}` ({term}`conjunction <Conjunction in Lean>`, {term}`natural number strict order <Natural number strict order in Lean>`, {term}`negation <Negation in Lean>`) that tests $0, 1, 2, \ldots$ in turn with {term}`if-then-else <If-then-else in Lean>`, by `WellFounded.fix` ({term}`well-founded recursion <Well-founded recursion in Lean>`) for the relation that relates $n + 1$ to $n$ when $p$ fails at every $k \le n$ ({term}`natural number order <Natural number order in Lean>`), which $h$ makes {term}`well founded <Well-founded relation in Lean>` through {term}`accessibility <Accessibility in Lean>`.

Least upper bound {tags}`math`
: For a {term}`subset` $S$ of a set with a {term}`partial order` $\le$, a least upper bound of $S$ is an {term}`upper bound` $u$ of $S$ with $u \le v$ for every upper bound $v$ of $S$.

Least upper bound in Lean {tags}`math, type theory`
: In a {term}`partial order <Partial order in Lean>`, $a$ is a least upper bound of a {term}`set <Set in Lean>` $s$, `IsLUB s a`, when $a \in$ `upperBounds s` and $a \in$ `lowerBounds (upperBounds s)` ({term}`upper bounds <Upper bounds in Lean>`, {term}`lower bounds <Lower bounds in Lean>`, {term}`conjunction <Conjunction in Lean>`).

Lebesgue integral {tags}`math, measure theory`
: For a {term}`measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$ and a function $f : \Omega \to [0, \infty]$, the integral $\int f \, d\mu$ is the {term}`least upper bound`, for the {term}`order <Extended nonnegative real order>` of $[0, \infty]$, of the set of the $x \in [0, \infty]$ such that $x = \int s \, d\mu$ ({term}`integral of a simple function`) for some {term}`simple function` $s$ with $0 \le s(\omega) \le f(\omega)$ for every $\omega \in \Omega$.

Lebesgue measure {tags}`math, measure theory`
: For a {term}`natural number` $n \ge 1$, Lebesgue measure $\lambda_n$ on the {term}`Borel sets <Borel set of Euclidean space>` of $\mathbb R^n$ is defined by recursion on $n$: $\lambda_1(E)$ is the {term}`Lebesgue outer measure` of $E$, identifying $\mathbb R^1$ with $\mathbb R$; and for $n \ge 2$, $\lambda_n(E) := \int \lambda_1\big(\{t \in \mathbb R : (x, t) \in E\}\big) \, d\lambda_{n - 1}(x)$, where $(x, t)$ is the {term}`stacked vector` of $x \in \mathbb R^{n - 1}$ and $(t) \in \mathbb R^1$ ({term}`Lebesgue integral`).

Lebesgue outer measure {tags}`math, measure theory`
: The Lebesgue outer measure of a {term}`subset` $A$ of $\mathbb R$ is the {term}`greatest lower bound` $\lambda^*(A)$ in $[0, \infty]$ of the sums $\sum_{k \in \mathbb N} (b_k - a_k)$ ({term}`infinite sum <Infinite sum of extended nonnegative reals>`) over the families of {term}`open intervals <Open interval>` $(a_k, b_k)$ with real numbers $a_k < b_k$ whose {term}`union <Indexed union>` contains $A$.

Left-commutative function in Lean {tags}`math, linear algebra, type theory`
: For types $\alpha$ and $\beta$, a function $f : \alpha \to \beta \to \beta$ is left-commutative, `LeftCommutative f`, when $f\,a_1\,(f\,a_2\,b) = f\,a_2\,(f\,a_1\,b)$ for all $a_1, a_2 : \alpha$ and $b : \beta$ ({term}`equality <Equality in Lean>`).

Lexical definition {tags}`math, logic`
: A {term}`definition` that states how its {term}`definiendum` is commonly used.

Limit at infinity {tags}`math, real analysis`
: For a {term}`subset` $S$ of $\mathbb R$ that is not {term}`bounded above`, a function $f : S \to \mathbb R$ has the limit $L \in \mathbb R$ at infinity, written $f(x) \to L$ as $x \to \infty$, when for every real number $\varepsilon > 0$ some real number $M$ has $|f(x) - L| < \varepsilon$ for every $x \in S$ with $x > M$ ({term}`absolute value`).

Limit inferior {tags}`math, real analysis`
: For a {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` whose {term}`range` is a {term}`bounded set`, the limit inferior of the sequence is $\liminf_n a_n := \sup_n \inf_{k \ge n} a_k$, the {term}`supremum` of the {term}`infima <Infimum>` of its tails.

Limit of a function {tags}`math, real analysis`
: For a {term}`subset` $S$ of $X$, a function $f : S \to Y$, where each of $X$ and $Y$ is $\mathbb R$ or some $\mathbb R^n$ ({term}`Euclidean space`), and a {term}`limit point` $a$ of $S$, $f$ has the limit $L \in Y$ at $a$, written $f(x) \to L$ as $x \to a$, when for every real number $\varepsilon > 0$ some real number $\delta > 0$ has $d(f(x), L) < \varepsilon$ for every $x \in S$ with $0 < d(x, a) < \delta$ ({term}`Euclidean distance`).

Limit of a sequence {tags}`math, real analysis`
: For a {term}`convergent sequence` $(a_n)_{n \in \mathbb N}$, the limit $\lim_{n \to \infty} a_n$ is the {term}`real number` $L$ with $a_n \to L$.

Limit point {tags}`math, real analysis`
: For a {term}`subset` $S$ of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`Euclidean space`), a limit point of $S$ is an $x \in X$ such that for every real number $\delta > 0$ some $y \in S$ has $0 < d(y, x) < \delta$ ({term}`Euclidean distance`).

Limit superior {tags}`math, real analysis`
: For a {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` whose {term}`range` is a {term}`bounded set`, the limit superior of the sequence is $\limsup_n a_n := \inf_n \sup_{k \ge n} a_k$, the {term}`infimum` of the {term}`suprema <Supremum>` of its tails.

Limit zero in Lean {tags}`math, number systems, type theory`
: An element $f$ of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` tends to zero, `LimZero f`, when for every $\varepsilon > 0$ there is an index $i$ with $\mathrm{abs}\,(f\,j) < \varepsilon$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier in Lean>`, with the {term}`natural number order <Natural number order in Lean>`, the {term}`lattice absolute value <Lattice absolute value in Lean>` and the {term}`rational linear order <Rational linear order in Lean>`).

Linear combination {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $v_1, \ldots, v_k \in \mathbb R^n$ and real numbers $c_1, \ldots, c_k$, the linear combination $\sum_{j = 1}^k c_j v_j$ is the vector in $\mathbb R^n$ with coordinates $\big(\sum_{j = 1}^k c_j v_j\big)_i := \sum_{j = 1}^k c_j (v_j)_i$ ({term}`finite sum`).

Linear combination in a vector space {tags}`math, linear algebra`
: For elements $v_1, \ldots, v_k$ of a {term}`real vector space` and real numbers $c_1, \ldots, c_k$, the linear combination $\sum_{j = 1}^k c_j v_j$ is defined by recursion on $k$: the combination of no elements is $0$, and $\sum_{j = 1}^{k + 1} c_j v_j := \sum_{j = 1}^k c_j v_j + c_{k + 1} v_{k + 1}$.

Linear map {tags}`math, linear algebra`
: For {term}`real vector spaces <Real vector space>` $V$ and $W$, a {term}`function` $f : V \to W$ is a linear map when $f(u + v) = f(u) + f(v)$ and $f(c v) = c f(v)$ for all $u, v \in V$ and every {term}`real number` $c$.

Linear model {tags}`math, probability theory, kalman filtering`
: For a {term}`matrix` $A \in \mathbb R^{m \times n}$, a linear model is an equation $y = A x + n$ between {term}`random vectors <Random vector>` $y$ and $n$ in $\mathbb R^m$ and a vector or random vector $x$ in $\mathbb R^n$ on one probability space, where the noise $n$ has {term}`square-integrable <Square-integrable function>` coordinates, $E n = 0$, and a {term}`positive definite <Positive definite matrix>` {term}`covariance matrix` $R := \operatorname{Cov}(n)$ ({term}`mean vector`, {term}`matrix-vector product`).

Linear order {tags}`math`
: A {term}`partial order` $\le$ on a set $A$ is a linear order when $a \le b$ or $b \le a$ for all $a, b \in A$.

Linear order in Lean {tags}`math, type theory`
: For a type $\alpha$, an instance of the class `LinearOrder α` is a {term}`partial order <Partial order in Lean>` $\le$, $<$ on $\alpha$ together with {term}`decisions <Decidable proposition in Lean>` of $a \le b$, $a < b$ and $a = b$, and functions $\min$, $\max$ and `compare`, with these laws: $a \le b \lor b \le a$ (a {term}`disjunction <Disjunction in Lean>`); $\min a\,b =$ `if a ≤ b then a else b` and $\max a\,b =$ `if a ≤ b then b else a` (an {term}`if-then-else <If-then-else in Lean>`, with {term}`equality <Equality in Lean>`); and `compare a b = compareOfLessAndEq a b` ({term}`comparison by less and equal <Comparison by less and equal in Lean>`).

Linear order of a lattice in Lean {tags}`math, type theory`
: For a {term}`lattice <Lattice in Lean>` $\alpha$ with a proof of $a \le b \lor b \le a$ for all $a$ and $b$ (a {term}`disjunction <Disjunction in Lean>`) and {term}`decisions <Decidable proposition in Lean>` of $a = b$, $a \le b$ and $a < b$, `Lattice.toLinearOrder α` is the {term}`linear order <Linear order in Lean>` on $\alpha$ with the order of the lattice, those decisions, the join $\sqcup$ as $\max$ and the meet $\sqcap$ as $\min$.

Linear state-space model {tags}`math, kalman filtering`
: A linear state-space model consists of {term}`matrices <Matrix>` $F_k \in \mathbb R^{s \times s}$ and $H_k \in \mathbb R^{m \times s}$, vectors $c_k \in \mathbb R^s$, and {term}`random vectors <Random vector>` $x_0, w_k \in \mathbb R^s$ and $v_k \in \mathbb R^m$ on one probability space, for $k \ge 1$, with {term}`square-integrable <Square-integrable function>` coordinates, such that $E w_k = 0$, $E v_k = 0$, $Q_k := \operatorname{Cov}(w_k)$ is {term}`positive semidefinite <Positive semidefinite matrix>`, $R_k := \operatorname{Cov}(v_k)$ is {term}`positive definite <Positive definite matrix>`, and every two random vectors at different places in the list $x_0, w_1, w_2, \ldots, v_1, v_2, \ldots$ are {term}`uncorrelated <Uncorrelated random vectors>`; its states $x_k = F_k x_{k - 1} + c_k + w_k$ and measurements $z_k = H_k x_k + v_k$ for $k \ge 1$ are defined by recursion on $k$ ({term}`mean vector`, {term}`covariance matrix`).

Linearly independent {tags}`math, linear algebra`
: {term}`Vectors <Vector>` $v_1, \ldots, v_k \in \mathbb R^n$ are linearly independent when $\sum_{j = 1}^k c_j v_j = 0$ holds for real numbers $c_1, \ldots, c_k$ only if $c_j = 0$ for every $j$ ({term}`linear combination`).

List append in Lean {tags}`math, lean-lang, type theory`
: For {term}`lists <List in Lean>` $l_1$ and $l_2$, the list $l_1$ `++` $l_2$ is defined by recursion on $l_1$: `[] ++ l₂ := l₂` and `(a :: l₁) ++ l₂ := a :: (l₁ ++ l₂)`.

List in Lean {tags}`math, lean-lang, linear algebra, type theory`
: For a type $\alpha$, `List α` is the inductive type with the constructors `nil : List α`, written `[]`, and `cons : α → List α → List α`, where `cons a l` is written `a :: l`. The kernel adds the recursor `List.rec`, with `List.rec n c [] ≡ n` and `List.rec n c (a :: l) ≡ c a l (List.rec n c l)`. The list `a :: b :: c :: []` is written `[a, b, c]`.

List length in Lean {tags}`math, lean-lang, type theory`
: The length of a {term}`list <List in Lean>` is the {term}`natural number <Natural number in Lean>` defined by recursion: `length [] := 0` and `length (a :: l) := length l + 1`.

List map in Lean {tags}`math, lean-lang, type theory`
: For a function $f : \alpha \to \beta$, `map f` is defined on {term}`lists <List in Lean>` by recursion: `map f [] := []` and `map f (a :: l) := f a :: map f l`.

List membership in Lean {tags}`math, lean-lang, linear algebra, type theory`
: For $a : \alpha$ and a {term}`list <List in Lean>` $l$, the proposition $a \in l$ (Lean's `List.Mem a l`) is the inductive family with two constructors: `head l : a ∈ a :: l`, and `tail b : a ∈ l → a ∈ b :: l`. The kernel adds the recursor `List.Mem.rec`.

List pairwise relation in Lean {tags}`math, lean-lang, type theory`
: For a relation $R$ on $\alpha$, `List.Pairwise R` is the inductive family of propositions on {term}`lists <List in Lean>` with two constructors: `nil : Pairwise R []`, and `cons : (∀ a′ ∈ l, R a a′) → Pairwise R l → Pairwise R (a :: l)` ({term}`list membership <List membership in Lean>`). The kernel adds the recursor `List.Pairwise.rec`.

List permutation in Lean {tags}`math, lean-lang, linear algebra, type theory`
: For {term}`lists <List in Lean>` $l_1$ and $l_2$, the proposition $l_1 \sim l_2$ (Lean's `List.Perm l₁ l₂`) is the inductive family with four constructors: `nil : [] ~ []`; `cons x : l₁ ~ l₂ → x :: l₁ ~ x :: l₂`; `swap x y l : y :: x :: l ~ x :: y :: l`; and `trans : l₁ ~ l₂ → l₂ ~ l₃ → l₁ ~ l₃`. The kernel adds the recursor `List.Perm.rec`.

List permutation setoid in Lean {tags}`math, lean-lang, type theory`
: For a type $\alpha$, Lean core's instance `List.isSetoid α` is the {term}`setoid <Setoid in Lean>` on {term}`lists <List in Lean>` of elements of $\alpha$ whose relation is {term}`permutation <List permutation in Lean>`, with the proof `Perm.eqv` that permutation is an equivalence relation.

List right fold in Lean {tags}`math, lean-lang, type theory`
: For a function $f : \alpha \to \beta \to \beta$ and $b : \beta$, `foldr f b` is defined on {term}`lists <List in Lean>` by recursion: `foldr f b [] := b` and `foldr f b (a :: l) := f a (foldr f b l)`.

List without duplicates in Lean {tags}`math, lean-lang, linear algebra, type theory`
: A {term}`list <List in Lean>` $l$ has no duplicates, `List.Nodup l`, when `Pairwise (· ≠ ·) l` ({term}`pairwise relation <List pairwise relation in Lean>`), with the {term}`inequality <Inequality in Lean>`.

Loewner order {tags}`math, linear algebra`
: For {term}`symmetric <Symmetric matrix>` $n \times n$ {term}`matrices <Matrix>` $A$ and $B$, $A \preceq B$, read "$A$ is at most $B$ in the Loewner order", when $B - A$ is a {term}`positive semidefinite matrix` ({term}`matrix difference`).

Logical equivalence in Lean {tags}`math, lean-lang, logic, type theory`
: For propositions $a$ and $b$, $a \leftrightarrow b$ (Lean's `Iff a b`) is the structure with the single constructor `Iff.intro : (a → b) → (b → a) → (a ↔ b)`. Its fields `mp : a → b` and `mpr : b → a` are the two directions.

Lower bound {tags}`math`
: For a {term}`subset` $S$ of a set $A$ with a {term}`partial order` $\le$, a lower bound of $S$ is an element $u \in A$ with $u \le s$ for every $s \in S$.

Lower bounds in Lean {tags}`math, type theory`
: In a {term}`partial order <Partial order in Lean>` $\alpha$, the lower bounds of a {term}`set <Set in Lean>` $s$ form the set `lowerBounds s := {x | ∀ a, a ∈ s → x ≤ a}`.

Lower sum {tags}`math, real analysis`
: For a function $f : [a, b] \to \mathbb R$ whose {term}`image` is a {term}`bounded set` and a {term}`partition <Partition of an interval>` $P = (t_0, \ldots, t_n)$ of $[a, b]$, the lower sum of $f$ for $P$ is $L(f, P) := \sum_{i = 1}^n m_i \, (t_i - t_{i - 1})$, where $m_i$ is the {term}`infimum` of the values of $f$ on $[t_{i - 1}, t_i]$ ({term}`finite sum`).

Lower triangular matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $L$ is lower triangular when $L_{ij} = 0$ for all $i, j \in \{1, \ldots, n\}$ with $i < j$.

MAP estimate {tags}`math, probability theory, kalman filtering`
: For {term}`random vectors <Random vector>` $X$ in $\mathbb R^n$ and $Z$ with a {term}`conditional density` $f_{X|Z}(\cdot \mid z)$ at $z$, a maximum a posteriori (MAP) estimate of $X$ given $Z = z$ is a point $x^* \in \mathbb R^n$ with $f_{X|Z}(x \mid z) \le f_{X|Z}(x^* \mid z)$ for every $x \in \mathbb R^n$.

Matrix {tags}`math, linear algebra`
: For {term}`natural numbers <Natural number>` $m$ and $n$, an $m \times n$ matrix $A$ is a function from $\{1, \ldots, m\}$ to $\mathbb R^n$ ({term}`Euclidean space`), whose value $A(i)$ is its $i$-th row; its entry in row $i$ and column $j$ is the real number $A_{ij}$, the $j$-th coordinate of $A(i)$, and the $m \times n$ matrices form the {term}`function set` $\mathbb R^{m \times n} := (\mathbb R^n)^{\{1, \ldots, m\}}$.

Matrix difference {tags}`math, linear algebra`
: For $m \times n$ {term}`matrices <Matrix>` $A$ and $B$, the difference $A - B$ is the $m \times n$ matrix with entries $(A - B)_{ij} := A_{ij} - B_{ij}$ ({term}`subtraction`).

Matrix multiplication {tags}`math, linear algebra`
: For an $m \times n$ {term}`matrix` $A$ and an $n \times p$ matrix $B$, the product $A B$ is the $m \times p$ matrix with entries $(A B)_{ik} := \sum_{j = 1}^n A_{ij} B_{jk}$ ({term}`finite sum`).

Matrix of a linear map {tags}`math, linear algebra`
: For a {term}`linear map` $f : \mathbb R^n \to \mathbb R^m$, the matrix of $f$ is the $m \times n$ {term}`matrix <Matrix of columns>` $\begin{bmatrix} f(e_1) & \cdots & f(e_n) \end{bmatrix}$ ({term}`standard basis vector`).

Matrix of columns {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $v_1, \ldots, v_k \in \mathbb R^n$, the matrix $\begin{bmatrix} v_1 & \cdots & v_k \end{bmatrix}$ is the $n \times k$ {term}`matrix` whose $j$-th {term}`column <Column of a matrix>` is $v_j$ for every $j \in \{1, \ldots, k\}$.

Matrix square root {tags}`math, linear algebra`
: For a {term}`positive semidefinite matrix` $M$, the square root $M^{1/2}$ of $M$ is the positive semidefinite matrix $S$ with $S S = M$ ({term}`matrix multiplication`).

Matrix sum {tags}`math, linear algebra`
: For $m \times n$ {term}`matrices <Matrix>` $A$ and $B$, the sum $A + B$ is the $m \times n$ matrix with entries $(A + B)_{ij} := A_{ij} + B_{ij}$.

Matrix transpose {tags}`math, linear algebra`
: For an $m \times n$ {term}`matrix` $A$, the transpose $A^\top$ is the $n \times m$ matrix with entries $(A^\top)_{ji} := A_{ij}$.

Matrix-vector product {tags}`math, linear algebra`
: For an $m \times n$ {term}`matrix` $A$ and a {term}`vector` $x \in \mathbb R^n$, the product $A x$ is the vector in $\mathbb R^m$ with coordinates $(A x)_i := \sum_{j = 1}^n A_{ij} x_j$ ({term}`finite sum`).

Maximum {tags}`math`
: For elements $a$ and $b$ of a set with a {term}`linear order` $\le$, $\max(a, b) := \begin{cases} b & \text{if } a \le b, \\ a & \text{otherwise} \end{cases}$ ({term}`definition by cases`).

Maximum likelihood estimate {tags}`math, probability theory, kalman filtering`
: For a family $(p_\theta)_{\theta \in \Theta}$ of {term}`probability densities <Probability density>` on $\mathbb R^m$ and an observed value $y \in \mathbb R^m$, a maximum likelihood estimate of $\theta$ is a $\theta^* \in \Theta$ with $p_\theta(y) \le p_{\theta^*}(y)$ for every $\theta \in \Theta$ ({term}`family`).

Mean {tags}`math, probability theory`
: For a {term}`probability measure` $\mu$ and an {term}`integrable function` $X$, the mean of $X$ is the real number $E_\mu X := \int X \, d\mu$, its {term}`integral <Integral of an integrable function>`.

Mean matrix {tags}`math, probability theory`
: For a {term}`random matrix` $M$ whose entries are {term}`integrable <Integrable function>`, the mean of $M$ is the {term}`matrix` $E M$ with entries $(E M)_{ij} := E_\mu M_{ij}$ ({term}`mean`).

Mean vector {tags}`math, probability theory, kalman filtering`
: For a {term}`random vector` $X$ in $\mathbb R^n$ whose coordinates are {term}`integrable <Integrable function>`, the mean of $X$ is the vector $E X \in \mathbb R^n$ with coordinates $(E X)_i := E_\mu X_i$ ({term}`mean`).

Measurable function {tags}`math, measure theory`
: For a {term}`measurable space` $(\Omega, \mathcal F)$, a function $X : \Omega \to \mathbb R$ is measurable when the {term}`preimage` $X^{-1}[A]$ is an element of $\mathcal F$ for every {term}`Borel set` $A$.

Measurable function to Euclidean space {tags}`math, measure theory, probability theory`
: For a {term}`measurable space` $(\Omega, \mathcal F)$ and $n \ge 1$, a function $X : \Omega \to \mathbb R^n$ is measurable when the {term}`preimage` $X^{-1}[A]$ is an element of $\mathcal F$ for every {term}`Borel set <Borel set of Euclidean space>` $A$ of $\mathbb R^n$.

Measurable function to the extended nonnegative reals {tags}`math, measure theory`
: For a {term}`measurable space` $(\Omega, \mathcal F)$, a function $f : \Omega \to [0, \infty]$ is measurable when $\{\omega \in \Omega : f(\omega) \le t\} \in \mathcal F$ for every real number $t \ge 0$ ({term}`extended nonnegative real number`, {term}`extended nonnegative real order`).

Measurable set for an outer measure {tags}`math, measure theory`
: For an {term}`outer measure` $\mu^*$ on a set $\Omega$, a {term}`subset` $E$ of $\Omega$ is measurable for $\mu^*$ when $\mu^*(A) = \mu^*(A \cap E) + \mu^*(A \setminus E)$ for every subset $A$ of $\Omega$ ({term}`intersection`, {term}`difference`, {term}`extended nonnegative real addition`).

Measurable space {tags}`math, measure theory`
: A measurable space $(\Omega, \mathcal F)$ is a {term}`set <Set>` $\Omega$ together with a {term}`σ-algebra <Sigma-algebra>` $\mathcal F$ on $\Omega$.

Measure {tags}`math, measure theory`
: For a {term}`measurable space` $(\Omega, \mathcal F)$, a measure is a function $\mu : \mathcal F \to [0, \infty]$ to the {term}`extended nonnegative real numbers <Extended nonnegative real number>` such that $\mu(\emptyset) = 0$ for the subset $\emptyset = \Omega \setminus \Omega$ of $\Omega$ with no elements ({term}`difference`), and $\mu\big(\bigcup_{n \in \mathbb N} A_n\big) = \sum_{n \in \mathbb N} \mu(A_n)$ ({term}`indexed union`, {term}`infinite sum <Infinite sum of extended nonnegative reals>`) for every {term}`pairwise disjoint family` $(A_n)_{n \in \mathbb N}$ of elements of $\mathcal F$.

Minimizer {tags}`math, linear algebra`
: For a function $f$ from a {term}`set <Set>` $S$ to $\mathbb R$, a minimizer of $f$ is an element $s^* \in S$ with $f(s^*) \le f(s)$ for every $s \in S$; when $f$ has exactly one minimizer, it is written $\operatorname{argmin}_{s \in S} f(s)$ ({term}`real number`).

Minimum {tags}`math`
: For elements $a$ and $b$ of a set with a {term}`linear order` $\le$, $\min(a, b) := \begin{cases} a & \text{if } a \le b, \\ b & \text{otherwise} \end{cases}$ ({term}`definition by cases`).

Minor matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n \ge 1$, a {term}`matrix` $A \in \mathbb R^{n \times n}$ and $i, j \in \{1, \ldots, n\}$, the minor matrix $A^{(i, j)}$ is the $(n - 1) \times (n - 1)$ matrix left when row $i$ and column $j$ of $A$ are deleted: $(A^{(i, j)})_{pq} := A_{\sigma_i(p), \sigma_j(q)}$, where $\sigma_k(r)$ is $r$ for $r < k$ and $r + 1$ for $r \ge k$.

Multiset addition in Lean {tags}`math, linear algebra, type theory`
: For {term}`multisets <Multiset in Lean>` $s$ and $t$, `s + t := Quotient.liftOn₂ s t (fun l₁ l₂ ↦ ↑(l₁ ++ l₂)) _`, with {term}`list append <List append in Lean>` and the {term}`two-argument lift <Quotient two-argument lift in Lean>`, where the proof `_` shows that permuting $l_1$ or $l_2$ does not change the result.

Multiset cons in Lean {tags}`math, type theory`
: For $a : \alpha$ and a {term}`multiset <Multiset in Lean>` $s$ of elements of $\alpha$, `a ::ₘ s := Quot.liftOn s (fun l ↦ ↑(a :: l)) _` ({term}`quotient lift <Quotient lift in Lean>`), where the proof `_` shows that $l_1 \sim l_2$ implies `↑(a :: l₁) = ↑(a :: l₂)` ({term}`list permutation <List permutation in Lean>`).

Multiset in Lean {tags}`math, linear algebra, type theory`
: For a type $\alpha$, Mathlib's type of multisets is the {term}`quotient <Quotient in Lean>` `Multiset α := Quotient (List.isSetoid α)` of the {term}`lists <List in Lean>` by the {term}`permutation setoid <List permutation setoid in Lean>`. The class `⟦l⟧` of a list $l$ is written `↑l`.

Multiset map in Lean {tags}`math, type theory`
: For a function $f : \alpha \to \beta$ and a {term}`multiset <Multiset in Lean>` $s$ of elements of $\alpha$, `map f s := Quot.liftOn s (fun l ↦ ↑(map f l)) _`, with {term}`list map <List map in Lean>` and the {term}`quotient lift <Quotient lift in Lean>`, where the proof `_` shows that permuting $l$ does not change the result.

Multiset membership in Lean {tags}`math, type theory`
: For $a : \alpha$ and a {term}`multiset <Multiset in Lean>` $s$ of elements of $\alpha$, the proposition `a ∈ s := Quot.liftOn s (fun l ↦ a ∈ l) _`, with {term}`list membership <List membership in Lean>` and the {term}`quotient lift <Quotient lift in Lean>`, where the proof `_` shows that permuting $l$ does not change the proposition.

Multiset right fold in Lean {tags}`math, type theory`
: For a {term}`left-commutative function <Left-commutative function in Lean>` $f : \alpha \to \beta \to \beta$, $b : \beta$ and a {term}`multiset <Multiset in Lean>` $s$ of elements of $\alpha$, `foldr f b s := Quot.liftOn s (fun l ↦ foldr f b l) _`, with the {term}`list right fold <List right fold in Lean>` and the {term}`quotient lift <Quotient lift in Lean>`, where the proof `_` shows that permuting $l$ does not change the result.

Multiset sum in Lean {tags}`math, linear algebra, type theory`
: For a {term}`commutative ring <Commutative ring in Lean>` $\alpha$, the sum of a {term}`multiset <Multiset in Lean>` $s$ of elements of $\alpha$ is `s.sum := foldr (· + ·) 0 s`, the {term}`multiset right fold <Multiset right fold in Lean>` of the addition of $\alpha$.

Multiset without duplicates in Lean {tags}`math, type theory`
: A {term}`multiset <Multiset in Lean>` $s$ has no duplicates when `Nodup s := Quot.liftOn s List.Nodup _`, with {term}`lists without duplicates <List without duplicates in Lean>` and the {term}`quotient lift <Quotient lift in Lean>`, where the proof `_` shows that permuting a list does not change the proposition.

Natural ceiling in Lean {tags}`math, type theory`
: In a {term}`floor ring <Floor ring in Lean>` $\alpha$, the natural ceiling of $a : \alpha$ (Mathlib's `Nat.ceil a`) is $\lceil a\rceil_+ :=$ `toNat ⌈a⌉`, with the {term}`integer to natural number <Integer to natural number in Lean>`.

Natural logarithm {tags}`math, real analysis`
: The natural logarithm is the function $\log : (0, \infty) \to \mathbb R$ that is the {term}`inverse function` of the {term}`exponential function` as a function from $\mathbb R$ to the {term}`open interval` $(0, \infty)$.

Natural number {tags}`math, number systems`
: The natural numbers are the elements of a {term}`set <Set>` $\mathbb N$ with an element $0$ and a function $n \mapsto n + 1$ from $\mathbb N$ to $\mathbb N$, the successor, such that $0 \neq n + 1$ for every $n \in \mathbb N$, $m + 1 = n + 1$ only if $m = n$, and every property that holds of $0$, and holds of $n + 1$ whenever it holds of $n$, holds of every element of $\mathbb N$.

Natural number addition in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, $m + n$ (Lean's `Nat.add`) is defined by recursion on $n$: $m + \mathrm{zero} := m$ and $m + \mathrm{succ}\,n := \mathrm{succ}\,(m + n)$.

Natural number addition in ZFC {tags}`math, number systems, set theory`
: Addition on $\mathbb N$ is the {term}`binary operation <Binary operation in ZFC>` $+$ on the {term}`natural numbers <Natural number in ZFC>` defined by recursion on the second argument: $m + 0 := m$ and $m + S(n) := S(m + n)$ for all $m, n \in \mathbb N$ ({term}`successor <Successor in ZFC>`, {term}`zero <Natural number zero in ZFC>`).

Natural number as a real number {tags}`math, real analysis`
: For a {term}`natural number` $n$, the real number $n$ is $c(n)$, where $c : \mathbb N \to \mathbb R$ is the function with $c(0) := 0$ and $c(k + 1) := c(k) + 1$ for every $k \in \mathbb N$, by recursion on $k$ ({term}`real number`).

Natural number Boolean equality in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, the {term}`Boolean <Boolean in Lean>` `Nat.beq m n` is defined by recursion: it is `true` for zero and zero, it is `Nat.beq m n` for $\mathrm{succ}\,m$ and $\mathrm{succ}\,n$, and it is `false` when exactly one of the two is zero.

Natural number Boolean order in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, the {term}`Boolean <Boolean in Lean>` `Nat.ble m n` is defined by recursion: it is `true` for zero and every $n$, `false` for $\mathrm{succ}\,m$ and zero, and `Nat.ble m n` for $\mathrm{succ}\,m$ and $\mathrm{succ}\,n$.

Natural number decidable equality in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, `Nat.decEq m n : Decidable (m = n)` is `⟨Nat.beq m n, _⟩`, which decides the {term}`equality <Equality in Lean>` $m = n$ with the {term}`Boolean equality <Natural number Boolean equality in Lean>`. The proof `_` is a proof of the {term}`Boolean reflection <Boolean reflection in Lean>` `Bool.Reflects (Nat.beq m n) (m = n)`, which makes $m = n$ a {term}`decidable proposition <Decidable proposition in Lean>`.

Natural number decidable order in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, `Nat.decLe m n : Decidable (m ≤ n)` is `⟨Nat.ble m n, _⟩`, which decides the {term}`order <Natural number order in Lean>` $m \le n$ with the {term}`Boolean order <Natural number Boolean order in Lean>`, where `_` is a proof of the {term}`Boolean reflection <Boolean reflection in Lean>` `Bool.Reflects (Nat.ble m n) (m ≤ n)`. It makes $m \le n$ a {term}`decidable proposition <Decidable proposition in Lean>`.

Natural number decidable strict order in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, `Nat.decLt m n : Decidable (m < n)` is `Nat.decLe (succ m) n`, the {term}`decision of the order <Natural number decidable order in Lean>` $\mathrm{succ}\,m \le n$, which is the {term}`strict order <Natural number strict order in Lean>` $m < n$. It makes $m < n$ a {term}`decidable proposition <Decidable proposition in Lean>`.

Natural number divisibility in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, $m \mid n$ ("$m$ divides $n$") is the {term}`existential quantifier <Existential quantifier in Lean>` $\exists c, n = m \cdot c$, using {term}`multiplication <Natural number multiplication in Lean>`.

Natural number division in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $x$ and $y$, $x / y$ (Lean's `Nat.div`) is `if 0 < y then Nat.div.go y x else zero`, using {term}`if-then-else <If-then-else in Lean>` and the {term}`strict order <Natural number strict order in Lean>`. Here `Nat.div.go y x` counts how many times $y$ can be subtracted from $x$ while $y \le x$, by structural recursion on a bound for $x$, as for the {term}`remainder <Natural number remainder in Lean>`.

Natural number in Lean {tags}`math, lean-lang, number systems, type theory`
: The type `Nat`, written $\mathbb N$, is the inductive type with the constructors `zero : ℕ` and `succ : ℕ → ℕ`. The kernel adds the recursor `Nat.rec`: for a type $C\,n$ given for each $n : \mathbb N$, from $z : C\,\mathrm{zero}$ and $s : (n : \mathbb N) \to C\,n \to C\,(\mathrm{succ}\,n)$ it gives `Nat.rec z s : (n : ℕ) → C n`, with `Nat.rec z s zero ≡ z` and `Nat.rec z s (succ n) ≡ s n (Nat.rec z s n)`.

Natural number in ZFC {tags}`math, number systems, set theory`
: The set of the natural numbers is $\mathbb N := \{n \in I : n \in J \text{ for every inductive set } J\}$, for an {term}`inductive set <Inductive set in ZFC>` $I$, and its elements are the natural numbers ({term}`set-builder notation <Set-builder notation in ZFC>`).

Natural number linear order in Lean {tags}`math, number systems, type theory`
: The instance `Nat.instLinearOrder` of the {term}`linear order <Linear order in Lean>` class on the {term}`natural numbers <Natural number in Lean>` takes $\le$ from `Nat.le` ({term}`natural number order <Natural number order in Lean>`) and $<$ from `Nat.lt` ({term}`natural number strict order <Natural number strict order in Lean>`), decides them with `Nat.decLe` ({term}`natural number decidable order <Natural number decidable order in Lean>`) and `Nat.decLt` ({term}`natural number decidable strict order <Natural number decidable strict order in Lean>`) and equality with `Nat.decEq` ({term}`natural number decidable equality <Natural number decidable equality in Lean>`), and keeps the class's defaults for `min`, `max` and `compare`.

Natural number multiplication in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, $m \cdot n$ (Lean's `Nat.mul`) is defined by recursion on $n$: $m \cdot \mathrm{zero} := \mathrm{zero}$ and $m \cdot \mathrm{succ}\,n := m \cdot n + m$, using {term}`addition <Natural number addition in Lean>`.

Natural number multiplication in ZFC {tags}`math, number systems, set theory`
: Multiplication on $\mathbb N$ is the {term}`binary operation <Binary operation in ZFC>` $\cdot$ on the {term}`natural numbers <Natural number in ZFC>` defined by recursion on the second argument: $m \cdot 0 := 0$ and $m \cdot S(n) := m \cdot n + m$ for all $m, n \in \mathbb N$ ({term}`addition <Natural number addition in ZFC>`).

Natural number one in ZFC {tags}`math, number systems, set theory`
: $1 := S(0)$, the natural number one ({term}`successor <Successor in ZFC>`, {term}`zero <Natural number zero in ZFC>`).

Natural number order in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $n$ and $m$, $n \le m$ (Lean's `Nat.le n m`) is the inductive proposition with the constructors `Nat.le.refl : n ≤ n` and `Nat.le.step : n ≤ m → n ≤ succ m`. The kernel adds the recursor `Nat.le.rec`, which proves a property of every $m$ with $n \le m$ from the property of $n$ and a step from $m$ to $\mathrm{succ}\,m$. $m \ge n$ means $n \le m$.

Natural number order in ZFC {tags}`math, number systems, set theory`
: For {term}`natural numbers <Natural number in ZFC>` $m$ and $n$, $m < n :\Leftrightarrow m \in n$, read "$m$ is less than $n$".

Natural number power in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, $m^n$ (Lean's `Nat.pow`) is defined by recursion on $n$: $m^{\mathrm{zero}} := \mathrm{succ}\,\mathrm{zero}$ and $m^{\mathrm{succ}\,n} := m^n \cdot m$, using {term}`multiplication <Natural number multiplication in Lean>`.

Natural number remainder in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $n$ and $m$, $n \% m$ (Lean's `Nat.mod`) is defined by cases on $n$: $\mathrm{zero} \% m := \mathrm{zero}$ and $\mathrm{succ}\,k \% m :=$ `if m ≤ succ k then Nat.modCore (succ k) m else succ k`, using {term}`if-then-else <If-then-else in Lean>` and the {term}`order <Natural number order in Lean>` on $\mathbb N$. Here `Nat.modCore x y` subtracts $y$ from $x$, with truncated {term}`subtraction <Natural number subtraction in Lean>`, as long as $0 < y \le x$, and returns what is left. It is defined by structural recursion on a bound for $x$: an extra argument, a natural number above $x$, that decreases by one at each step.

Natural number strict order in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $n$ and $m$, $n < m$ (Lean's `Nat.lt`) is $\mathrm{succ}\,n \le m$, using the {term}`order <Natural number order in Lean>` on $\mathbb N$. $m > n$ means $n < m$.

Natural number subtraction in Lean {tags}`math, number systems, type theory`
: For {term}`natural numbers <Natural number in Lean>` $m$ and $n$, $m - n$ (Lean's `Nat.sub`) is defined by recursion on $n$: $m - \mathrm{zero} := m$ and $m - \mathrm{succ}\,n := \mathrm{pred}\,(m - n)$, using the {term}`predecessor <Predecessor in Lean>`.

Natural number to rational in Lean {tags}`math, number systems, type theory`
: For a {term}`natural number <Natural number in Lean>` $n$, the rational `natCast n` (Lean's instance `NatCast ℚ`) is `Rat.ofInt (ofNat n)`, the {term}`integer <Integer in Lean>` `ofNat n` {term}`as a rational <Integer to rational in Lean>`.

Natural number zero in ZFC {tags}`math, number systems, set theory`
: $0 := \emptyset$, the natural number zero ({term}`empty set <Empty set in ZFC>`, {term}`natural number <Natural number in ZFC>`).

Negation in Lean {tags}`math, lean-lang, logic, type theory`
: For a proposition $a$, the negation $\lnot a$ is $a \to$ {term}`False <False in Lean>`: a proof of $\lnot a$ turns every proof of $a$ into a proof of `False`.

Negation of a natural number in Lean {tags}`math, number systems, type theory`
: For a {term}`natural number <Natural number in Lean>` $n$, the {term}`integer <Integer in Lean>` `Int.negOfNat n` is defined by cases on $n$: `negOfNat zero := 0` and `negOfNat (succ m) := negSucc m`, using the {term}`integer zero <Integer zero and one in Lean>`.

Negation of a set in Lean {tags}`math, type theory`
: For a type $\alpha$ with a negation $x \mapsto -x$ and a {term}`set <Set in Lean>` $s$ of elements of $\alpha$, $-s :=$ `{x | −x ∈ s}`.

Negative part {tags}`math, measure theory`
: For a function $X$ from a {term}`set <Set>` $\Omega$ to $\mathbb R$, the negative part of $X$ is the function $X^- : \Omega \to \mathbb R$ with $X^-(\omega) := \max(-X(\omega), 0)$ for every $\omega \in \Omega$ ({term}`maximum`).

No-data prediction {tags}`math, kalman filtering`
: For an estimate $\hat x$ of a state $x$ that moves by $x' = F x + c + w$, the no-data prediction of $x'$ is $\hat x'_- := F \hat x + c$, the {term}`matrix-vector product` of $F$ with the estimate, plus the known input ({term}`vector sum`).

Non-strict order in ZFC {tags}`math, set theory`
: For a {term}`relation <Relation in ZFC>` $<$ on a set $A$ and elements $a, b \in A$, $a \le b :\Leftrightarrow (a < b \lor a = b)$ ({term}`disjunction <Disjunction in ZFC>`, {term}`equality <Equality in ZFC>`).

Nonempty set {tags}`math`
: A {term}`set <Set>` is nonempty when at least one object is an element of it.

Nonempty set in Lean {tags}`math, type theory`
: A {term}`set <Set in Lean>` $s$ is nonempty, `s.Nonempty`, when $\exists x, x \in s$ (an {term}`existential quantifier <Existential quantifier in Lean>`).

Nonempty type in Lean {tags}`math, lean-lang, type theory`
: For a type $\alpha$, `Nonempty α` is the inductive proposition with the single constructor `Nonempty.intro (val : α) : Nonempty α`.

Nonnegative rational in Lean {tags}`math, number systems, type theory`
: The type `NNRat`, written $\mathbb Q_{\ge 0}$, is the {term}`subtype <Subtype in Lean>` `{q : ℚ // 0 ≤ q}` of {term}`rational numbers <Rational number in Lean>` that are at least the {term}`rational zero <Rational numerals in Lean>` in the {term}`rational order <Rational order in Lean>`.

Nonnegative real number {tags}`math, number systems`
: The nonnegative real numbers are the elements of $[0, \infty) := \{r \in \mathbb R : 0 \le r\}$, the {term}`real numbers <Real number>` $r$ with $0 \le r$.

Nth root {tags}`math, real analysis`
: For a {term}`natural number` $n \ge 1$ and a {term}`real number` $a \ge 0$, the $n$-th root $\sqrt[n]{a}$ of $a$ is the real number $b \ge 0$ with $b^n = a$ ({term}`power`).

Null set {tags}`math, measure theory`
: For a {term}`measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$, a null set is a set $N \in \mathcal F$ with $\mu(N) = 0$.

Null space {tags}`math, linear algebra`
: For a {term}`matrix` $A \in \mathbb R^{m \times n}$, the null space of $A$ is the set $\operatorname{null} A := \{x \in \mathbb R^n : A x = 0\}$ ({term}`matrix-vector product`).

Observable pair {tags}`math, kalman filtering`
: For {term}`matrices <Matrix>` $F \in \mathbb R^{s \times s}$ and $H \in \mathbb R^{m \times s}$ with $s \ge 1$, the pair $(F, H)$ is observable when only $x = 0$ in $\mathbb R^s$ has $H F^j x = 0$ for every {term}`natural number` $j < s$, where $F^0 = I$ and $F^{j + 1} = F F^j$ ({term}`matrix-vector product`, {term}`matrix multiplication`, {term}`identity matrix`).

One-element set {tags}`math`
: A {term}`set <Set>` $A$ has exactly one element when some $a \in A$ has $x = a$ for every $x \in A$.

Open ball {tags}`math, real analysis`
: For a real number $r > 0$ and $x \in X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`Euclidean space`), the open ball of radius $r$ around $x$ is $B(x, r) := \{y \in X : d(y, x) < r\}$ ({term}`Euclidean distance`).

Open interval {tags}`math, real analysis`
: For {term}`real numbers <Real number>` $a$ and $b$, the open interval from $a$ to $b$ is $(a, b) := \{t \in \mathbb R : a < t < b\}$; the open intervals $(a, \infty)$ and $(-\infty, b)$ have the same definition without the condition at $\infty$ or $-\infty$.

Open set {tags}`math, real analysis`
: A {term}`subset` $U$ of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`Euclidean space`), is open when for every $x \in U$ some real number $\delta > 0$ has $y \in U$ for every $y \in X$ with $d(y, x) < \delta$ ({term}`Euclidean distance`).

Option type in Lean {tags}`math, lean-lang, type theory`
: For a type $\alpha$, `Option α` is the inductive type with the constructors `none : Option α` and `some : α → Option α`. The kernel adds the recursor `Option.rec`.

Ordered field {tags}`math`
: An ordered field is a {term}`field` with a {term}`linear order` $\le$ such that, for all $a$, $b$ and $c$ in it, $a \le b$ implies $a + c \le b + c$, and $0 < a$ and $0 < b$ imply $0 < a \cdot b$ ({term}`strict order`).

Ordered integral domain in ZFC {tags}`math, number systems, set theory`
: An ordered integral domain is a {term}`commutative ring <Commutative ring in ZFC>` $R$ with $0 \neq 1$, in which $a \cdot b = 0$ implies $a = 0$ or $b = 0$, together with a {term}`strict total order <Strict total order in ZFC>` $<$ on $R$ such that, for all $a, b, c \in R$, $a < b$ implies $a + c < b + c$, and $0 < a$ and $0 < b$ imply $0 < a \cdot b$.

Ordered pair in ZFC {tags}`math, set theory`
: The ordered pair of {term}`sets <Set in ZFC>` $a$ and $b$ is $(a, b) := \{\{a\}, \{a, b\}\}$ ({term}`pair set <Pair set in ZFC>`, {term}`singleton <Singleton in ZFC>`).

Ordering in Lean {tags}`math, lean-lang, type theory`
: The type `Ordering` is the inductive type with the three constructors `lt`, `eq` and `gt`.

Orthogonal matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $Q$ is orthogonal when $Q^\top Q = I_n$ and $Q Q^\top = I_n$ ({term}`matrix transpose`, {term}`identity matrix`).

Orthogonal projection {tags}`math, linear algebra`
: For elements $v_1, \ldots, v_k$ of a {term}`real vector space` with a {term}`semi-inner product`, whose {term}`Gram matrix` $G$ is {term}`invertible <Invertible matrix>`, and an element $u$, the orthogonal projection of $u$ onto their {term}`span <Span in a vector space>` is the linear combination $\sum_{j = 1}^k c_j v_j$ with $c = G^{-1} b$, for the vector $b$ with $b_j = \langle u, v_j \rangle$ for every $j$ ({term}`linear combination in a vector space`, {term}`inverse matrix`, {term}`matrix-vector product`).

Orthogonal vectors {tags}`math, linear algebra`
: Elements $u$ and $v$ of a {term}`real vector space` with a {term}`semi-inner product` are orthogonal when $\langle u, v \rangle = 0$.

Ostensive definition {tags}`math, logic`
: A {term}`definition` whose {term}`definiens` supplies meaning by pointing out members of the category labeled by the {term}`definiendum`.

Outer measure {tags}`math, measure theory`
: For a {term}`set <Set>` $\Omega$, an outer measure on $\Omega$ is a function $\mu^*$ from the {term}`power set` of $\Omega$ to the {term}`extended nonnegative real numbers <Extended nonnegative real number>` such that $\mu^*(\emptyset) = 0$, $\mu^*(A) \le \mu^*(B)$ whenever $A \subseteq B$, and $\mu^*\big(\bigcup_{n \in \mathbb N} A_n\big) \le \sum_{n \in \mathbb N} \mu^*(A_n)$ ({term}`indexed union`, {term}`infinite sum <Infinite sum of extended nonnegative reals>`) for every {term}`family` $(A_n)_{n \in \mathbb N}$ of {term}`subsets <Subset>` of $\Omega$.

Outer product {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $x \in \mathbb R^m$ and $y \in \mathbb R^n$, the outer product $x y^\top$ is the $m \times n$ {term}`matrix` with entries $(x y^\top)_{ij} := x_i y_j$.

Pair of natural numbers {tags}`math, real analysis`
: A pair of natural numbers is a function $p$ from the set $\{k \in \mathbb N : 1 \le k \le 2\}$, written $\{1, 2\}$, to $\mathbb N$, written $(p(1), p(2))$; the pairs are the elements of the {term}`function set` $\mathbb N^2 := \mathbb N^{\{1, 2\}}$ ({term}`natural number`).

Pair set in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $a$ and $b$, the pair $\{a, b\}$ is the set $p$ with $x \in p \leftrightarrow (x = a \lor x = b)$ for every $x$ ({term}`equality <Equality in ZFC>`, {term}`disjunction <Disjunction in ZFC>`).

Pairwise disjoint family {tags}`math`
: A {term}`family` $(A_i)_{i \in I}$ of {term}`subsets <Subset>` of a {term}`set <Set>` $X$ is pairwise disjoint when $A_i$ and $A_j$ are {term}`disjoint <Disjoint sets>` for every two distinct $i, j \in I$.

Pairwise disjoint family in Lean {tags}`math, type theory`
: A family $s : \iota \to$ `Set α` of {term}`sets <Set in Lean>` is pairwise disjoint, `Pairwise (Disjoint on s)`, when `Disjoint (s i) (s j)` for all $i, j : \iota$ with $i \ne j$ ({term}`disjoint sets <Disjoint sets in Lean>`, {term}`inequality <Inequality in Lean>`).

Partial derivative {tags}`math, real analysis`
: For an {term}`open set` $U$ of $\mathbb R^n$ ({term}`Euclidean space`), a function $f : U \to \mathbb R$, a point $x \in U$ and $i \in \{1, \ldots, n\}$, let $x^{i, t}$ be the point whose $i$-th coordinate is $x_i + t$ and whose other coordinates are those of $x$; when $g : t \mapsto f(x^{i, t})$, on the set of the real numbers $t$ with $x^{i, t} \in U$, is differentiable at $0$, the partial derivative of $f$ at $x$ in the $i$-th coordinate is $\frac{\partial f}{\partial x_i}(x) := g'(0)$ ({term}`derivative`, {term}`definition by cases`).

Partial order {tags}`math`
: A partial order on a {term}`set <Set>` $A$ is a {term}`relation` $\le$ on $A$ such that, for all $a, b, c \in A$: $a \le a$; $a \le b$ and $b \le c$ imply $a \le c$; and $a \le b$ and $b \le a$ imply $a = b$.

Partial order in Lean {tags}`math, type theory`
: For a type $\alpha$, an instance of the class `PartialOrder α` provides relations $\le$ and $<$ on $\alpha$ with these laws, for all $a, b, c : \alpha$: $a \le a$; $a \le b \to b \le c \to a \le c$; $a < b \leftrightarrow a \le b \land \lnot(b \le a)$; and $a \le b \to b \le a \to a = b$ ({term}`logical equivalence <Logical equivalence in Lean>`, {term}`conjunction <Conjunction in Lean>`, {term}`negation <Negation in Lean>`, {term}`equality <Equality in Lean>`).

Partial sum {tags}`math, real analysis`
: For a {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>`, the partial sums $s_N$, for $N \in \mathbb N$, are defined by recursion on $N$: $s_0 := 0$ and $s_{N + 1} := s_N + a_N$.

Partition of an interval {tags}`math, real analysis`
: For {term}`real numbers <Real number>` $a < b$ and a {term}`natural number` $n \ge 1$, a partition of $[a, b]$ into $n$ parts is a function $t : \{0, \ldots, n\} \to \mathbb R$ with $t_0 = a$, $t_n = b$ and $t_{i - 1} < t_i$ for every $i \in \{1, \ldots, n\}$ ({term}`closed interval`).

Pi {tags}`math, real analysis`
: The number $\pi$ is the least {term}`real number` $x > 0$ with $\sin(x) = 0$ ({term}`sine`).

Pi-system {tags}`math, measure theory`
: For a {term}`set <Set>` $\Omega$, a π-system on $\Omega$ is a {term}`nonempty <Nonempty set>` set $\mathcal P$ of {term}`subsets <Subset>` of $\Omega$ such that $A \cap B \in \mathcal P$ for all $A, B \in \mathcal P$ ({term}`intersection`).

Pointwise convergence {tags}`math, real analysis`
: For a {term}`set <Set>` $S$, a {term}`sequence` $(f_n)_{n \in \mathbb N}$ of functions $S \to \mathbb R$ converges pointwise to a function $f : S \to \mathbb R$ when $f_n(x) \to f(x)$ for every $x \in S$ ({term}`convergent sequence`).

Positive Cauchy sequence in Lean {tags}`math, number systems, type theory`
: An element $f$ of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>` is positive, `Pos f`, when there are $K > 0$ and an index $i$ with $K \le f\,j$ for all $j \ge i$ (an {term}`existential quantifier <Existential quantifier in Lean>`, with the {term}`natural number order <Natural number order in Lean>` and the {term}`rational linear order <Rational linear order in Lean>`).

Positive definite matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $M$ is positive definite when it is {term}`symmetric <Symmetric matrix>` and $0 < x^\top M x$ for every {term}`vector` $x \in \mathbb R^n$ with $x \neq 0$ ({term}`bilinear form`, {term}`strict order`).

Positive part {tags}`math, measure theory`
: For a function $X$ from a {term}`set <Set>` $\Omega$ to $\mathbb R$, the positive part of $X$ is the function $X^+ : \Omega \to \mathbb R$ with $X^+(\omega) := \max(X(\omega), 0)$ for every $\omega \in \Omega$ ({term}`maximum`).

Positive semidefinite matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $M$ is positive semidefinite when it is {term}`symmetric <Symmetric matrix>` and $0 \le x^\top M x$ for every {term}`vector` $x \in \mathbb R^n$ ({term}`bilinear form`).

Power {tags}`math`
: For an element $a$ of a {term}`commutative ring` and a {term}`natural number` $n$, the power $a^n$ is defined by recursion on $n$: $a^0 := 1$ and $a^{n + 1} := a^n \cdot a$.

Power series {tags}`math, real analysis`
: For a {term}`sequence` $(c_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` and a real number $a$, the power series with coefficients $c_n$ and center $a$ is the function $x \mapsto \sum_{n = 0}^\infty c_n (x - a)^n$ on the set of the real numbers $x$ for which the {term}`series converges <Convergent series>` ({term}`sum of a series`, {term}`power`).

Power set {tags}`math`
: For a {term}`set <Set>` $A$, a power set of $A$ is a set $\mathcal P(A)$ whose elements are exactly the {term}`subsets <Subset>` of $A$.

Power set in ZFC {tags}`math, set theory`
: For a {term}`set <Set in ZFC>` $A$, the power set $\mathcal P(A)$ is the set $P$ with $x \in P \leftrightarrow x \subseteq A$ for every $x$ ({term}`subset <Subset in ZFC>`).

Predecessor in Lean {tags}`math, number systems, type theory`
: For a {term}`natural number <Natural number in Lean>` $n$, `Nat.pred n` is defined by recursion on $n$: $\mathrm{pred}\,\mathrm{zero} := \mathrm{zero}$ and $\mathrm{pred}\,(\mathrm{succ}\,n) := n$.

Preimage {tags}`math`
: For a function $f$ from a {term}`set <Set>` $A$ to a set $B$ and a {term}`subset` $T$ of $B$, the preimage of $T$ under $f$ is $f^{-1}[T] := \{a \in A : f(a) \in T\}$.

Preimage in Lean {tags}`math, type theory`
: For a function $f : \alpha \to \beta$ and a {term}`set <Set in Lean>` $t$ of elements of $\beta$, the preimage is `f ⁻¹' t := {x | f x ∈ t}`.

Preimage in ZFC {tags}`math, set theory`
: For a {term}`function <Function in ZFC>` $f : A \to B$ and a {term}`subset <Subset in ZFC>` $T$ of $B$, $f^{-1}[T] := \{a \in A : f(a) \in T\}$ ({term}`set-builder notation <Set-builder notation in ZFC>`).

Primitive {tags}`math, logic`
: (Of a {term}`definition`) it explains its {term}`definiendum` to the reader, but no proof may replace the definiendum by the {term}`definiens`. 

Primitive term {tags}`math, logic`
: (Of a development) a term that the development uses without defining it.

Probability density {tags}`math, probability theory`
: For a {term}`natural number` $n \ge 1$, a probability density on $\mathbb R^n$ is a {term}`measurable function <Measurable function to the extended nonnegative reals>` $f : \mathbb R^n \to [0, \infty]$, for the {term}`Borel sets <Borel set of Euclidean space>` of $\mathbb R^n$, with $\int f \, d\lambda_n = 1$ ({term}`Lebesgue measure`, {term}`Lebesgue integral`).

Probability measure {tags}`math, probability theory`
: A {term}`measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$ is a probability measure when $\mu(\Omega) = 1$.

Probability space {tags}`math, probability theory`
: A probability space is a {term}`measurable space` $(\Omega, \mathcal F)$ with a {term}`probability measure` $\mu$ on it; the elements of $\Omega$ are its outcomes, and the sets in $\mathcal F$ are its events.

Product measure {tags}`math, measure theory`
: For {term}`σ-finite measures <Sigma-finite measure>` $\mu$ on $(\Omega, \mathcal F)$ and $\nu$ on $(\Lambda, \mathcal G)$, the product measure $\mu \times \nu$ is the function on the {term}`product σ-algebra <Product sigma-algebra>` $\mathcal F \otimes \mathcal G$ with $(\mu \times \nu)(E) := \int \nu\big(\{\lambda \in \Lambda : (\omega, \lambda) \in E\}\big) \, d\mu(\omega)$ ({term}`Lebesgue integral`).

Product sigma-algebra {tags}`math, measure theory`
: For {term}`measurable spaces <Measurable space>` $(\Omega, \mathcal F)$ and $(\Lambda, \mathcal G)$, the product σ-algebra $\mathcal F \otimes \mathcal G$ is the σ-algebra on $\Omega \times \Lambda$ ({term}`Cartesian product`) {term}`generated by <Generated sigma-algebra>` the sets $\{(\omega, \lambda) \in \Omega \times \Lambda : \omega \in A \text{ and } \lambda \in B\}$ with $A \in \mathcal F$ and $B \in \mathcal G$.

Quotient in Lean {tags}`math, lean-lang, type theory`
: For a {term}`setoid <Setoid in Lean>` $s$ on a type $\alpha$, the quotient type `Quotient s` is `Quot s.r`, the kernel's quotient of $\alpha$ by the relation of $s$, and the element of `Quotient s` that $a : \alpha$ maps to, written `⟦a⟧`, is `Quot.mk s.r a`.

Quotient in ZFC {tags}`math, set theory`
: For an {term}`equivalence relation <Equivalence relation in ZFC>` $\sim$ on a set $A$, $A/{\sim} := \{c \in \mathcal P(A) : c = [a] \text{ for some } a \in A\}$ ({term}`equivalence class <Equivalence class in ZFC>`, {term}`power set <Power set in ZFC>`).

Quotient lift in Lean {tags}`math, lean-lang, type theory`
: For a {term}`setoid <Setoid in Lean>` on a type $\alpha$, a function $f : \alpha \to \beta$ and a proof $h$ that $a \approx b$ implies $f\,a = f\,b$, the function `Quotient.lift f h` from the {term}`quotient <Quotient in Lean>` to $\beta$ is `Quot.lift f h`, the kernel's lift. `Quotient.liftOn q f h` is `Quotient.lift f h q`, the same function with its argument first.

Quotient map in Lean {tags}`math, lean-lang, type theory`
: For types $\alpha$ and $\beta$ with {term}`setoids <Setoid in Lean>`, a function $f : \alpha \to \beta$ and a proof $h$ that $a \approx b$ implies $f\,a \approx f\,b$, Mathlib's `Quotient.map f h` is `Quot.map f h`, which is `Quot.lift (fun a ↦ ⟦f a⟧) _`, a function between the {term}`quotients <Quotient in Lean>`, where the proof `_` is built from $h$.

Quotient two-argument lift in Lean {tags}`math, lean-lang, type theory`
: For {term}`setoids <Setoid in Lean>` on types $\alpha$ and $\alpha'$, a function $f : \alpha \to \alpha' \to \beta$, and a proof $h$ that $a_1 \approx b_1$ and $a_2 \approx b_2$ imply $f\,a_1\,a_2 = f\,b_1\,b_2$, the two-argument lift `Quotient.lift₂ f h q₁ q₂` is `Quotient.lift (fun a ↦ Quotient.lift (f a) _ q₂) _ q₁`, a {term}`quotient lift <Quotient lift in Lean>` of quotient lifts, where the two proofs `_` are built from $h$. `Quotient.liftOn₂ q₁ q₂ f h` is `Quotient.lift₂ f h q₁ q₂`, the same function with its arguments first.

Quotient two-argument map in Lean {tags}`math, lean-lang, type theory`
: For types $\alpha$, $\alpha'$ and $\beta$ with {term}`setoids <Setoid in Lean>`, a function $f : \alpha \to \alpha' \to \beta$ and a proof $h$ that $a_1 \approx b_1$ and $a_2 \approx b_2$ imply $f\,a_1\,a_2 \approx f\,b_1\,b_2$, Mathlib's `Quotient.map₂ f h` is `Quotient.lift₂ (fun a b ↦ ⟦f a b⟧) _`, a {term}`two-argument lift <Quotient two-argument lift in Lean>` with values in the {term}`quotient <Quotient in Lean>` of $\beta$, where the proof `_` is built from $h$.

Radius of convergence {tags}`math, real analysis`
: For a {term}`power series` with coefficients $c_n$, let $S$ be the set of the real numbers $r \ge 0$ for which some real number $B$ has $|c_n| \, r^n \le B$ for every $n \in \mathbb N$; the radius of convergence of the power series is the {term}`supremum` of $S$ if $S$ is {term}`bounded above`, and $\infty$ otherwise.

Random matrix {tags}`math, probability theory`
: For a {term}`probability measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$, a random $m \times n$ matrix is a function $M : \Omega \to \mathbb R^{m \times n}$ whose entries $M_{ij} : \omega \mapsto M(\omega)_{ij}$ are {term}`random variables <Random variable>` ({term}`matrix`).

Random variable {tags}`math, probability theory`
: For a {term}`probability measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$, a random variable is a {term}`measurable function` $X : \Omega \to \mathbb R$.

Random vector {tags}`math, probability theory, kalman filtering`
: For a {term}`probability measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$ and $n \ge 1$, a random vector in $\mathbb R^n$ is a {term}`measurable function <Measurable function to Euclidean space>` $X : \Omega \to \mathbb R^n$, with coordinates the {term}`random variables <Random variable>` $X_i : \omega \mapsto X(\omega)_i$.

Range {tags}`math`
: For a function $f$ from a {term}`set <Set>` $A$ to a set $B$, the range of $f$ is $\operatorname{ran} f := \{b \in B : b = f(a) \text{ for some } a \in A\}$.

Range in Lean {tags}`math, type theory`
: For a function $f : \alpha \to \beta$, the range is the {term}`set <Set in Lean>` `Set.range f := {y | ∃ x, f x = y}` ({term}`existential quantifier <Existential quantifier in Lean>`, {term}`equality <Equality in Lean>`).

Range in ZFC {tags}`math, set theory`
: For a {term}`function <Function in ZFC>` $f : A \to B$, $\operatorname{ran} f := \{b \in B : b = f(a) \text{ for some } a \in A\}$ ({term}`set-builder notation <Set-builder notation in ZFC>`).

Rank {tags}`math, linear algebra`
: For a {term}`matrix` $A \in \mathbb R^{m \times n}$, the rank of $A$ is $\operatorname{rank} A := \dim \operatorname{col} A$, the {term}`dimension` of its {term}`column space`.

Rational addition in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, with $g$ the {term}`greatest common divisor <Greatest common divisor in Lean>` $\gcd\,a.\mathrm{den}\,b.\mathrm{den}$, the sum $a + b$ (Lean's `Rat.add`) is $\langle a.\mathrm{num} \cdot b.\mathrm{den} + b.\mathrm{num} \cdot a.\mathrm{den},\ a.\mathrm{den} \cdot b.\mathrm{den}\rangle$ if $g = 1$. Otherwise it is the {term}`reduction <Rational reduction by a divisor in Lean>` `maybeNormalize N ((a.den / g) · b.den) g₁`, with $N$ the integer $a.\mathrm{num} \cdot (b.\mathrm{den}/g) + b.\mathrm{num} \cdot (a.\mathrm{den}/g)$ and $g_1$ the greatest common divisor $\gcd\,(\mathtt{natAbs}\,N)\,g$, using the {term}`absolute value <Integer absolute value in Lean>`. The denominators are cast to integers with `ofNat` in the numerators. The operations are {term}`integer addition <Integer addition in Lean>`, {term}`integer multiplication <Integer multiplication in Lean>`, {term}`natural number multiplication <Natural number multiplication in Lean>` and {term}`natural number division <Natural number division in Lean>`, and the case split is an {term}`if-then-else <If-then-else in Lean>`.

Rational Boolean order in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, the {term}`Boolean <Boolean in Lean>` `Rat.blt a b` is defined by cases: it is `true` if $a.\mathrm{num} < 0 \le b.\mathrm{num}$; otherwise, if $a.\mathrm{num} = 0$, it is `decide (0 < b.num)`; otherwise it is `false` if $0 < a.\mathrm{num}$ and $b.\mathrm{num} \le 0$; and otherwise it is `decide (a.num · ofNat b.den < b.num · ofNat a.den)`. The conditions are {term}`decidable propositions <Decidable proposition in Lean>` by the {term}`integer decidable order <Integer decidable order in Lean>`, the {term}`integer decidable strict order <Integer decidable strict order in Lean>` and the {term}`integer decidable equality <Integer decidable equality in Lean>`, combined with {term}`Boolean and <Boolean and in Lean>`, and the cases are an {term}`if-then-else <If-then-else in Lean>`.

Rational commutative ring in Lean {tags}`math, number systems, type theory`
: The instance `Rat.commRing` of the {term}`commutative ring <Commutative ring in Lean>` class on the {term}`rational numbers <Rational number in Lean>` takes $0$ and $1$ ({term}`rational numerals <Rational numerals in Lean>`), $+$ ({term}`rational addition <Rational addition in Lean>`), $\cdot$ ({term}`rational multiplication <Rational multiplication in Lean>`), $-a$ ({term}`rational negation <Rational negation in Lean>`) and $a - b$ ({term}`rational subtraction <Rational subtraction in Lean>`) from `Rat`. Its `natCast` is the {term}`cast of natural numbers <Natural number to rational in Lean>`, its `intCast` is `Rat.ofInt` ({term}`integer to rational <Integer to rational in Lean>`), its `nsmul n q` is `natCast n · q`, its `zsmul z q` is `Rat.ofInt z · q`, and its `npow n q` is the {term}`rational power <Rational power in Lean>` $q^n$.

Rational decidable equality in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, the instance `DecidableEq Rat`, which Lean derives, decides the {term}`equality <Equality in Lean>` $a = b$ with an {term}`if-then-else <If-then-else in Lean>`: it decides $a.\mathrm{num} = b.\mathrm{num}$ by the {term}`integer decidable equality <Integer decidable equality in Lean>`, then $a.\mathrm{den} = b.\mathrm{den}$ by the {term}`natural number decidable equality <Natural number decidable equality in Lean>`. It makes $a = b$ a {term}`decidable proposition <Decidable proposition in Lean>`.

Rational decidable order in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, `Rat.instDecidableLe a b : Decidable (a ≤ b)` is `Bool.decEq (Rat.blt b a) false`, Lean's decision of the {term}`equality <Equality in Lean>` of two {term}`Booleans <Boolean in Lean>`, since the {term}`rational order <Rational order in Lean>` $a \le b$ is `Rat.blt b a = false`. It makes $a \le b$ a {term}`decidable proposition <Decidable proposition in Lean>`.

Rational decidable strict order in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, `Rat.instDecidableLt a b : Decidable (a < b)` is `Bool.decEq (Rat.blt a b) true`, Lean's decision of the {term}`equality <Equality in Lean>` of two {term}`Booleans <Boolean in Lean>`, since the {term}`rational strict order <Rational strict order in Lean>` $a < b$ is `Rat.blt a b = true`. It makes $a < b$ a {term}`decidable proposition <Decidable proposition in Lean>`.

Rational division in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, $a / b$ (Lean's `Rat.div`) is $a \cdot b^{-1}$, using {term}`rational multiplication <Rational multiplication in Lean>` and the {term}`rational inverse <Rational inverse in Lean>`.

Rational field in Lean {tags}`math, number systems, type theory`
: The instance `Rat.instField` of the {term}`field <Field in Lean>` class on the {term}`rational numbers <Rational number in Lean>` extends the {term}`rational commutative ring <Rational commutative ring in Lean>`. Its inverse is `Rat.inv` (the {term}`rational inverse <Rational inverse in Lean>`), its division is `Rat.div` ({term}`rational division <Rational division in Lean>`), its `zpow z q` is `Rat.zpow q z` (the {term}`rational integer power <Rational integer power in Lean>`), its `ratCast q` is $q$, its `nnratCast q` is `q.val` for a {term}`nonnegative rational <Nonnegative rational in Lean>` $q$, its `qsmul q a` is $q \cdot a$, and its `nnqsmul q a` is $q.\mathrm{val} \cdot a$, with {term}`rational multiplication <Rational multiplication in Lean>`.

Rational floor in Lean {tags}`math, number systems, type theory`
: For a {term}`rational number <Rational number in Lean>` $q$, `Rat.floor q` is `if q.den = 1 then q.num else q.num / ofNat q.den`, an {term}`integer <Integer in Lean>`, with {term}`if-then-else <If-then-else in Lean>`, {term}`natural number decidable equality <Natural number decidable equality in Lean>` for the condition, and {term}`integer division <Integer division in Lean>`.

Rational floor ring in Lean {tags}`math, number systems, type theory`
: The instance `FloorRing ℚ`, which is `FloorRing.ofFloor ℚ Rat.floor _`, is the {term}`floor ring <Floor ring in Lean>` structure on the {term}`rational numbers <Rational number in Lean>`, for the {term}`rational linear order <Rational linear order in Lean>` and the {term}`rational commutative ring <Rational commutative ring in Lean>`, whose floor is the {term}`rational floor <Rational floor in Lean>` and whose ceiling of $q$ is $-\mathtt{Rat.floor}\,(-q)$, with {term}`rational negation <Rational negation in Lean>` and {term}`integer negation <Integer negation in Lean>`.

Rational integer power in Lean {tags}`math, number systems, type theory`
: For a {term}`rational number <Rational number in Lean>` $q$ and an {term}`integer <Integer in Lean>` $z$, `Rat.zpow q z` is defined by cases on $z$: `Rat.zpow q (ofNat n)` is the {term}`power <Rational power in Lean>` $q^n$, and `Rat.zpow q (negSucc n)` is $(q^{\mathrm{succ}\,n})^{-1}$, using the {term}`rational inverse <Rational inverse in Lean>`.

Rational inverse in Lean {tags}`math, number systems, type theory`
: For a {term}`rational number <Rational number in Lean>` $a$, $a^{-1}$ (Lean's `Rat.inv`) is $\langle -\mathtt{ofNat}\,a.\mathrm{den},\ \mathtt{natAbs}\,a.\mathrm{num}\rangle$ if $a.\mathrm{num} < 0$, $\langle \mathtt{ofNat}\,a.\mathrm{den},\ \mathtt{natAbs}\,a.\mathrm{num}\rangle$ if $0 < a.\mathrm{num}$, and $a$ otherwise, using {term}`integer negation <Integer negation in Lean>`, the {term}`absolute value <Integer absolute value in Lean>`, and {term}`if-then-else <If-then-else in Lean>` decided by the {term}`integer decidable strict order <Integer decidable strict order in Lean>`.

Rational linear order in Lean {tags}`math, number systems, type theory`
: The instance `Rat.linearOrder` of the {term}`linear order <Linear order in Lean>` class on the {term}`rational numbers <Rational number in Lean>` takes $\le$ from the {term}`rational order <Rational order in Lean>` and $<$ from the {term}`rational strict order <Rational strict order in Lean>`, decides them by the {term}`rational decidable order <Rational decidable order in Lean>` and the {term}`rational decidable strict order <Rational decidable strict order in Lean>` and equality by the {term}`rational decidable equality <Rational decidable equality in Lean>`, and uses the class's own definitions of $\min$, $\max$ and `compare`.

Rational multiplication in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, the product $a \cdot b$ (Lean's `Rat.mul`) is $\langle (a.\mathrm{num} / g_1) \cdot (b.\mathrm{num} / g_2),\ (a.\mathrm{den} / g_2) \cdot (b.\mathrm{den} / g_1)\rangle$, where $g_1$ is the {term}`greatest common divisor <Greatest common divisor in Lean>` $\gcd\,(\mathtt{natAbs}\,a.\mathrm{num})\,b.\mathrm{den}$ and $g_2$ is $\gcd\,(\mathtt{natAbs}\,b.\mathrm{num})\,a.\mathrm{den}$, using the {term}`absolute value <Integer absolute value in Lean>`, {term}`integer division <Integer division in Lean>`, {term}`integer multiplication <Integer multiplication in Lean>`, {term}`natural number division <Natural number division in Lean>` and {term}`natural number multiplication <Natural number multiplication in Lean>`.

Rational negation in Lean {tags}`math, number systems, type theory`
: For a {term}`rational number <Rational number in Lean>` $a$, $-a$ (Lean's `Rat.neg`) is $\langle -a.\mathrm{num},\ a.\mathrm{den}\rangle$, using {term}`integer negation <Integer negation in Lean>`.

Rational normalization in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $n$ and a {term}`natural number <Natural number in Lean>` $d \ne \mathrm{zero}$, `Rat.normalize n d` is `maybeNormalize n d (gcd (natAbs n) d)`: the {term}`reduction <Rational reduction by a divisor in Lean>` of $n$ and $d$ by the {term}`greatest common divisor <Greatest common divisor in Lean>` of the {term}`absolute value <Integer absolute value in Lean>` of $n$ and $d$, with the proofs that this reduction takes.

Rational number {tags}`math, real analysis`
: The rational numbers are the elements of $\mathbb Q := \{x \in \mathbb R : x = k / n \text{ for some } k \in \mathbb Z \text{ and some } n \in \mathbb N \text{ with } n \ge 1\}$ ({term}`integer`, {term}`natural number as a real number`, {term}`division`).

Rational number addition in ZFC {tags}`math, number systems, set theory`
: Addition on $\mathbb Q$ is the {term}`binary operation <Binary operation in ZFC>` $+$ on the {term}`rational numbers <Rational number in ZFC>` with $a/b + c/d := (ad + cb)/(bd)$ for all $a, c \in \mathbb Z$ and $b, d \in \mathbb Z \setminus \{0\}$ ({term}`addition <Integer addition in ZFC>` and {term}`multiplication <Integer multiplication in ZFC>` on ℤ).

Rational number in Lean {tags}`math, number systems, type theory`
: The type `Rat`, written $\mathbb Q$, is the structure with four fields: a numerator `num : ℤ`, an {term}`integer <Integer in Lean>`; a denominator `den : ℕ`, a {term}`natural number <Natural number in Lean>`; a proof `den_nz : den ≠ zero` of an {term}`inequality <Inequality in Lean>`; and a proof `reduced : Nat.Coprime (natAbs num) den` that the {term}`absolute value <Integer absolute value in Lean>` of the numerator and the denominator are {term}`coprime <Coprime in Lean>`. We write $\langle n, d\rangle$ for the rational with numerator $n$ and denominator $d$, leaving out the proofs. The kernel adds the recursor `Rat.rec`, with `Rat.rec f ⟨n, d, h, c⟩ ≡ f n d h c`.

Rational number in ZFC {tags}`math, number systems, set theory`
: The set of the rational numbers is the {term}`quotient <Quotient in ZFC>` $\mathbb Q := (\mathbb Z \times (\mathbb Z \setminus \{0\}))/{\sim}$ by the {term}`rational pair relation <Rational pair relation in ZFC>` $\sim$, and $a/b$ denotes the class of $(a, b)$.

Rational number multiplication in ZFC {tags}`math, number systems, set theory`
: Multiplication on $\mathbb Q$ is the {term}`binary operation <Binary operation in ZFC>` $\cdot$ on the {term}`rational numbers <Rational number in ZFC>` with $(a/b) \cdot (c/d) := (ac)/(bd)$ for all $a, c \in \mathbb Z$ and $b, d \in \mathbb Z \setminus \{0\}$ ({term}`multiplication on ℤ <Integer multiplication in ZFC>`).

Rational number negation in ZFC {tags}`math, number systems, set theory`
: Negation on $\mathbb Q$ is the {term}`function <Function in ZFC>` $- : \mathbb Q \to \mathbb Q$ with $-(a/b) := (-a)/b$ for all $a \in \mathbb Z$ and $b \in \mathbb Z \setminus \{0\}$ ({term}`rational number <Rational number in ZFC>`, {term}`negation on ℤ <Integer negation in ZFC>`).

Rational number order in ZFC {tags}`math, number systems, set theory`
: For {term}`rational numbers <Rational number in ZFC>` $a/b$ and $c/d$ with $a, c \in \mathbb Z$ and positive $b, d \in \mathbb Z$, $a/b < c/d :\Leftrightarrow a \cdot d < c \cdot b$ ({term}`order on ℤ <Integer order in ZFC>`, {term}`multiplication on ℤ <Integer multiplication in ZFC>`).

Rational numerals in Lean {tags}`math, number systems, type theory`
: A numeral $n$, read as a {term}`rational number <Rational number in Lean>`, is `natCast n`, the {term}`natural number <Natural number in Lean>` that $n$ denotes {term}`cast to a rational <Natural number to rational in Lean>`. This gives the rationals $0 =$ `natCast zero` and $1 =$ `natCast (succ zero)`.

Rational order in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, $a \le b$ is the {term}`equality <Equality in Lean>` `Rat.blt b a = false`, using the {term}`rational Boolean order <Rational Boolean order in Lean>`.

Rational pair relation in ZFC {tags}`math, number systems, set theory`
: The rational pair relation is the {term}`relation <Relation in ZFC>` $\sim$ on $\mathbb Z \times (\mathbb Z \setminus \{0\})$ with $(a, b) \sim (c, d) :\Leftrightarrow a \cdot d = c \cdot b$ ({term}`multiplication on ℤ <Integer multiplication in ZFC>`, {term}`difference <Difference in ZFC>`).

Rational power in Lean {tags}`math, number systems, type theory`
: For a {term}`rational number <Rational number in Lean>` $q$ and a {term}`natural number <Natural number in Lean>` $n$, $q^n$ (Lean's `Rat.pow`) is $\langle q.\mathrm{num}^n,\ q.\mathrm{den}^n\rangle$, using the {term}`integer power <Integer power in Lean>` and the {term}`natural number power <Natural number power in Lean>`.

Rational reduction by a divisor in Lean {tags}`math, number systems, type theory`
: For an {term}`integer <Integer in Lean>` $n$ and {term}`natural numbers <Natural number in Lean>` $d$ and $g$, with proofs that $g$ {term}`divides <Natural number divisibility in Lean>` $d$, that `ofNat g` {term}`divides <Integer divisibility in Lean>` $n$, and that the result is a valid {term}`rational number <Rational number in Lean>`, `Rat.maybeNormalize n d g` is $\langle n, d\rangle$ if $g = 1$, and $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$ otherwise, using {term}`if-then-else <If-then-else in Lean>`, {term}`integer division <Integer division in Lean>` and {term}`natural number division <Natural number division in Lean>`.

Rational strict order in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, $a < b$ is the {term}`equality <Equality in Lean>` `Rat.blt a b = true`, using the {term}`rational Boolean order <Rational Boolean order in Lean>`.

Rational subtraction in Lean {tags}`math, number systems, type theory`
: For {term}`rational numbers <Rational number in Lean>` $a$ and $b$, $a - b$ (Lean's `Rat.sub`) is computed as in {term}`rational addition <Rational addition in Lean>`, with {term}`integer subtraction <Integer subtraction in Lean>` in place of addition in the numerator: with $g = 1$ it is $\langle a.\mathrm{num} \cdot b.\mathrm{den} - b.\mathrm{num} \cdot a.\mathrm{den},\ a.\mathrm{den} \cdot b.\mathrm{den}\rangle$.

Real arithmetic in Lean {tags}`math, number systems, type theory`
: The constants $0$ and $1$, the operations $+$, $-a$ and $\cdot$, and the casts `natCast n`, `intCast z`, `ratCast q` and `nnratCast q` on {term}`real numbers <Real number in Lean>`, for a {term}`natural number <Natural number in Lean>` $n$, an {term}`integer <Integer in Lean>` $z$, a {term}`rational number <Rational number in Lean>` $q$ and a {term}`nonnegative rational <Nonnegative rational in Lean>` $q$, are those of the {term}`Cauchy completion operations <Cauchy completion operations in Lean>` and the {term}`Cauchy completion constants <Cauchy completion constants in Lean>` wrapped by the constructor: each constant $c$ of $\mathbb R$ is $\langle c\rangle$, with $c$ the same constant of the completion, $\langle a\rangle \star \langle b\rangle$ is $\langle a \star b\rangle$ for $\star$ each of $+$ and $\cdot$, and $-\langle a\rangle$ is $\langle -a\rangle$.

Real commutative ring in Lean {tags}`math, number systems, type theory`
: The instance `Real.commRing` of the {term}`commutative ring <Commutative ring in Lean>` class on the {term}`real numbers <Real number in Lean>` takes $0$, $1$, $+$, $\cdot$, $-a$, `natCast` and `intCast` from the {term}`real arithmetic <Real arithmetic in Lean>`, and $a - b$ from the {term}`real subtraction <Real subtraction in Lean>`. Its power, scalar multiple and integer scalar multiple are Mathlib's `npowRec`, `nsmulRec` and `zsmulRec`, defined by recursion on the {term}`natural number <Natural number in Lean>` and by cases on the {term}`integer <Integer in Lean>`: `npow 0 a` is $1$ and `npow (n + 1) a` is `npow n a · a`; `nsmul 0 a` is $0$ and `nsmul (n + 1) a` is `nsmul n a + a`; `zsmul (ofNat n) a` is `nsmul n a` and `zsmul (negSucc n) a` is `−nsmul (n + 1) a`.

Real conditionally complete linear order in Lean {tags}`math, number systems, type theory`
: The instance of the {term}`conditionally complete linear order <Conditionally complete linear order in Lean>` class on the {term}`real numbers <Real number in Lean>` is built from the {term}`real linear order <Real linear order in Lean>` and the {term}`real lattice <Real lattice in Lean>`, with `sSup` the {term}`real supremum <Real supremum in Lean>` and `sInf` the {term}`real infimum <Real infimum in Lean>`.

Real field in Lean {tags}`math, number systems, type theory`
: The instance `Real.instField` of the {term}`field <Field in Lean>` class on the {term}`real numbers <Real number in Lean>` extends the {term}`real commutative ring <Real commutative ring in Lean>`. Its inverse is `Real.inv′` (the {term}`real inverse <Real inverse in Lean>`), and its division $a / b$ is $a \cdot b^{-1}$. Its integer power is Mathlib's default `zpowRec`, defined by cases on the {term}`integer <Integer in Lean>`: `zpow (ofNat n) a` is $a^n$, and `zpow (negSucc n) a` is $(a^{n+1})^{-1}$. Its `ratCast` and `nnratCast` are those of the {term}`real arithmetic <Real arithmetic in Lean>`, and its `qsmul q a` and `nnqsmul q a` are `ratCast q · a` and `nnratCast q · a`, for a {term}`rational number <Rational number in Lean>` or a {term}`nonnegative rational <Nonnegative rational in Lean>` $q$.

Real floor in Lean {tags}`math, number systems, type theory`
: The instance `FloorRing ℝ`, which is `Archimedean.floorRing ℝ`, is the {term}`floor ring <Floor ring in Lean>` structure on the {term}`real numbers <Real number in Lean>`, for the {term}`real linear order <Real linear order in Lean>` and the {term}`real commutative ring <Real commutative ring in Lean>`, whose floor of $x$ is the {term}`integer <Integer in Lean>` `Classical.choose (exists_floor′ x _ _)` ({term}`Classical choose <Classical choose in Lean>`), and whose ceiling of $x$ is $-\lfloor -x\rfloor$ ({term}`integer negation <Integer negation in Lean>`).

Real from a Cauchy sequence in Lean {tags}`math, number systems, type theory`
: For an element $f$ of the {term}`Cauchy sequence type <Cauchy sequence type in Lean>`, `Real.mk f` is the {term}`real number <Real number in Lean>` $\langle \mathtt{mk}\,f\rangle$, where `mk f` is the class of $f$ in the {term}`Cauchy completion <Cauchy completion in Lean>`.

Real infimum in Lean {tags}`math, number systems, type theory`
: For a {term}`set <Set in Lean>` $s$ of {term}`real numbers <Real number in Lean>`, `sInf s := −sSup (−s)`, with the {term}`real supremum <Real supremum in Lean>`, the {term}`negation of a set <Negation of a set in Lean>` and the negation of the {term}`real arithmetic <Real arithmetic in Lean>`.

Real inverse in Lean {tags}`math, number systems, type theory`
: For a {term}`real number <Real number in Lean>` $\langle a\rangle$, `Real.inv′ ⟨a⟩` is $\langle a^{-1}\rangle$, with the {term}`Cauchy completion inverse <Cauchy completion inverse in Lean>`.

Real lattice in Lean {tags}`math, number systems, type theory`
: The instance of the {term}`distributive lattice <Distributive lattice in Lean>` class on the {term}`real numbers <Real number in Lean>` takes $\sqcup$ and $\sqcap$ from the {term}`real lattice operations <Real lattice operations in Lean>`, and its order from the {term}`real partial order <Real partial order in Lean>`.

Real lattice operations in Lean {tags}`math, number systems, type theory`
: The join $\sqcup$ and the meet $\sqcap$ on {term}`real numbers <Real number in Lean>` are the {term}`Cauchy sequence lattice operations <Cauchy sequence lattice operations in Lean>`, passed to the {term}`Cauchy completion <Cauchy completion in Lean>` with `Quotient.map₂` (the {term}`two-argument map <Quotient two-argument map in Lean>`) and wrapped by the constructor: for $\star$ each of $\sqcup$ and $\sqcap$, $\langle ⟦f⟧\rangle \star \langle ⟦g⟧\rangle$ is $\langle ⟦f \star g⟧\rangle$.

Real linear order in Lean {tags}`math, number systems, type theory`
: The instance `Real.linearOrder` of the {term}`linear order <Linear order in Lean>` class on the {term}`real numbers <Real number in Lean>` is `Lattice.toLinearOrder ℝ`, the {term}`linear order of a lattice <Linear order of a lattice in Lean>` for the {term}`real lattice <Real lattice in Lean>`, with the decisions of $a = b$, $a \le b$ and $a < b$ given by {term}`classical decidability <Classical decidability in Lean>`.

Real number {tags}`math, number systems`
: The real numbers are the elements of $\mathbb R$, a {term}`complete ordered field`.

Real number addition in ZFC {tags}`math, number systems, set theory`
: Addition on $\mathbb R$ is the {term}`binary operation <Binary operation in ZFC>` $+$ on the {term}`real numbers <Real number in ZFC>` with $\alpha + \beta := \{r \in \mathbb Q : r = p + q \text{ for some } p \in \alpha \text{ and some } q \in \beta\}$ ({term}`addition on ℚ <Rational number addition in ZFC>`).

Real number in Lean {tags}`math, number systems, type theory`
: The type `Real`, written $\mathbb R$, is the structure with one field, `cauchy`, an element of the {term}`Cauchy completion <Cauchy completion in Lean>` `CauSeq.Completion.Cauchy abs` of the {term}`rational numbers <Rational number in Lean>`, where $\mathrm{abs}$ is the {term}`lattice absolute value <Lattice absolute value in Lean>`. Its constructor is `ofCauchy`, and we write $\langle c\rangle$ for `ofCauchy c`. The kernel adds the recursor `Real.rec`, with `Real.rec f ⟨c⟩ ≡ f c`.

Real number in ZFC {tags}`math, number systems, set theory`
: The set of the real numbers is $\mathbb R := \{\alpha \in \mathcal P(\mathbb Q) : \alpha \text{ is a Dedekind cut}\}$ ({term}`Dedekind cut <Dedekind cut in ZFC>`, {term}`power set <Power set in ZFC>`).

Real number multiplication in ZFC {tags}`math, number systems, set theory`
: Multiplication on $\mathbb R$ is the {term}`binary operation <Binary operation in ZFC>` $\cdot$ on the {term}`real numbers <Real number in ZFC>` defined by cases on the signs, with $\le$ the {term}`non-strict order <Non-strict order in ZFC>` of the {term}`order <Real number order in ZFC>` $<$: $\alpha \cdot \beta := 0^* \cup \{pq : p \in \alpha, q \in \beta, 0 \le p, 0 \le q\}$ when $0^* \le \alpha$ and $0^* \le \beta$; $\alpha \cdot \beta := -((-\alpha) \cdot \beta)$ when $\alpha < 0^* \le \beta$; $\alpha \cdot \beta := -(\alpha \cdot (-\beta))$ when $\beta < 0^* \le \alpha$; and $\alpha \cdot \beta := (-\alpha) \cdot (-\beta)$ when $\alpha < 0^*$ and $\beta < 0^*$ ({term}`zero <Real number zero in ZFC>`, {term}`negation <Real number negation in ZFC>`, {term}`multiplication on ℚ <Rational number multiplication in ZFC>`).

Real number negation in ZFC {tags}`math, number systems, set theory`
: Negation on $\mathbb R$ is the {term}`function <Function in ZFC>` $- : \mathbb R \to \mathbb R$ with $-\alpha := \{p \in \mathbb Q : -p - r \notin \alpha \text{ for some } r \in \mathbb Q \text{ with } 0 < r\}$ ({term}`real number <Real number in ZFC>`, {term}`negation on ℚ <Rational number negation in ZFC>`, {term}`addition on ℚ <Rational number addition in ZFC>`).

Real number one in ZFC {tags}`math, number systems, set theory`
: $1^* := \{q \in \mathbb Q : q < 1\}$, the one of the {term}`real numbers <Real number in ZFC>` ({term}`order on ℚ <Rational number order in ZFC>`).

Real number order in ZFC {tags}`math, number systems, set theory`
: For {term}`real numbers <Real number in ZFC>` $\alpha$ and $\beta$, $\alpha < \beta :\Leftrightarrow (\alpha \subseteq \beta \land \alpha \neq \beta)$ ({term}`subset <Subset in ZFC>`).

Real number zero in ZFC {tags}`math, number systems, set theory`
: $0^* := \{q \in \mathbb Q : q < 0\}$, the zero of the {term}`real numbers <Real number in ZFC>` ({term}`order on ℚ <Rational number order in ZFC>`).

Real order in Lean {tags}`math, number systems, type theory`
: For {term}`real numbers <Real number in Lean>` $x$ and $y$, $x \le y$ is the {term}`disjunction <Disjunction in Lean>` $x < y \lor x = y$, with the {term}`real strict order <Real strict order in Lean>` and {term}`equality <Equality in Lean>`.

Real partial order in Lean {tags}`math, number systems, type theory`
: The instance `Real.partialOrder` of the {term}`partial order <Partial order in Lean>` class on the {term}`real numbers <Real number in Lean>` takes $\le$ from the {term}`real order <Real order in Lean>` and $<$ from the {term}`real strict order <Real strict order in Lean>`.

Real power {tags}`math, real analysis`
: For {term}`real numbers <Real number>` $x > 0$ and $a$, the real power $x^a$ is $\exp(a \log x)$ ({term}`exponential function`, {term}`natural logarithm`).

Real strict order in Lean {tags}`math, number systems, type theory`
: For {term}`real numbers <Real number in Lean>` $\langle x\rangle$ and $\langle y\rangle$, $\langle x\rangle < \langle y\rangle$ is `Real.lt ⟨x⟩ ⟨y⟩ := Quotient.liftOn₂ x y (f g ↦ f < g)`: the {term}`strict order on sequences <Cauchy sequence strict order in Lean>`, passed to the {term}`quotient <Quotient in Lean>` with the {term}`two-argument lift <Quotient two-argument lift in Lean>`.

Real subtraction in Lean {tags}`math, number systems, type theory`
: For {term}`real numbers <Real number in Lean>` $a$ and $b$, $a - b := a + -b$, with the {term}`real arithmetic <Real arithmetic in Lean>`.

Real supremum in Lean {tags}`math, number systems, type theory`
: For a {term}`set <Set in Lean>` $s$ of {term}`real numbers <Real number in Lean>`, `sSup s` is defined by cases with a {term}`dependent if-then-else <Dependent if-then-else in Lean>`: if $s$ is {term}`nonempty <Nonempty set in Lean>` and {term}`bounded above <Bounded above in Lean>` (a {term}`conjunction <Conjunction in Lean>`, decided by {term}`classical decidability <Classical decidability in Lean>`), it is `Classical.choose` ({term}`Classical choose <Classical choose in Lean>`) of the proof `Real.exists_isLUB` that $s$ has a {term}`least upper bound <Least upper bound in Lean>`, and otherwise it is $0$.

Real vector space {tags}`math, linear algebra`
: A real vector space is a {term}`set <Set>` $V$ with an element $0$ and operations that give $u + v \in V$ and $c v \in V$ for all $u, v \in V$ and every {term}`real number` $c$, such that for all $u, v, w \in V$ and $a, b \in \mathbb R$: $(u + v) + w = u + (v + w)$, $u + v = v + u$, $v + 0 = v$, $v + (-1) v = 0$, $a(u + v) = a u + a v$, $(a + b) v = a v + b v$, $(ab) v = a (b v)$ and $1 v = v$.

Recursive definition {tags}`math, logic`
: (Of a function on the {term}`natural numbers <Natural number>`) a pair of requirements: its value at $0$, and its value at $n + 1$ in terms of its value at $n$.

Reduced row echelon form {tags}`math, linear algebra`
: A {term}`matrix` $R \in \mathbb R^{m \times n}$ is in reduced row echelon form, with the pivot columns $j_1 < \cdots < j_r$ in $\{1, \ldots, n\}$, when for every $i \le r$ the $j_i$-th {term}`column <Column of a matrix>` of $R$ is $e_i$ and $R_{ij} = 0$ for every $j < j_i$, and every row after the $r$-th is zero ({term}`standard basis vector`).

Relation {tags}`math`
: A relation on a {term}`set <Set>` $A$ is a property $R$ of two elements of $A$, and $a \mathrel{R} b$ says that $R$ holds of $a$ and $b$.

Relation in ZFC {tags}`math, set theory`
: A relation from a {term}`set <Set in ZFC>` $A$ to a set $B$ is a {term}`subset <Subset in ZFC>` $R$ of $A \times B$, and $a\,R\,b$ means $(a, b) \in R$. A relation on $A$ is a relation from $A$ to $A$ ({term}`Cartesian product <Cartesian product in ZFC>`).

Restriction in ZFC {tags}`math, set theory`
: For a {term}`function <Function in ZFC>` $f : A \to B$ and a {term}`subset <Subset in ZFC>` $S$ of $A$, $f|_S := \{p \in f : p = (a, f(a)) \text{ for some } a \in S\}$ ({term}`ordered pair <Ordered pair in ZFC>`, {term}`set-builder notation <Set-builder notation in ZFC>`).

Riccati equation {tags}`math, kalman filtering`
: For matrices $F \in \mathbb R^{s \times s}$ and $H \in \mathbb R^{m \times s}$, a {term}`positive semidefinite matrix` $Q \in \mathbb R^{s \times s}$ and a {term}`positive definite matrix` $R \in \mathbb R^{m \times m}$, the (discrete algebraic) Riccati equation for a positive semidefinite $\Pi \in \mathbb R^{s \times s}$ is $\Pi = F \big( \Pi - \Pi H^\top (H \Pi H^\top + R)^{-1} H \Pi \big) F^\top + Q$ ({term}`matrix transpose`, {term}`inverse matrix`).

Riemann integrable function {tags}`math, real analysis`
: For {term}`real numbers <Real number>` $a < b$, a function $f : [a, b] \to \mathbb R$ whose {term}`image` is a {term}`bounded set` is Riemann integrable when the {term}`supremum` of its {term}`lower sums <Lower sum>` is equal to the {term}`infimum` of its {term}`upper sums <Upper sum>`.

Riemann integral {tags}`math, real analysis`
: For a {term}`Riemann integrable function` $f : [a, b] \to \mathbb R$, the Riemann integral $\int_a^b f(t) \, dt$ is the {term}`supremum` of the {term}`lower sums <Lower sum>` of $f$; $\int_b^a f(t) \, dt$ is $-\int_a^b f(t) \, dt$, and $\int_a^a f(t) \, dt$ is $0$.

Scalar multiple of a matrix {tags}`math, linear algebra`
: For a {term}`real number` $c$ and an $m \times n$ {term}`matrix` $A$, the scalar multiple $c A$ is the $m \times n$ matrix with entries $(c A)_{ij} := c \, A_{ij}$.

Scalar multiple of a vector {tags}`math, linear algebra`
: For a {term}`real number` $c$ and a {term}`vector` $x \in \mathbb R^n$, the scalar multiple $c x$ is the vector in $\mathbb R^n$ with coordinates $(c x)_i := c \, x_i$.

Schur complement {tags}`math, linear algebra`
: For a {term}`block matrix` $M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}$ with square diagonal blocks $A$ and $D$, the Schur complement of an {term}`invertible <Invertible matrix>` diagonal block is $M/D := A - B D^{-1} C$ when the block is $D$, and $D - C A^{-1} B$, written $M/A$, when the block is $A$ ({term}`inverse matrix`, {term}`matrix multiplication`, {term}`matrix difference`).

Semi-inner product {tags}`math, linear algebra`
: A semi-inner product on a {term}`real vector space` $V$ assigns a real number $\langle u, v \rangle$ to all $u, v \in V$, such that for all $u, v, w \in V$ and $a, b \in \mathbb R$: $\langle u, v \rangle = \langle v, u \rangle$, $\langle a u + b v, w \rangle = a \langle u, w \rangle + b \langle v, w \rangle$ and $0 \le \langle v, v \rangle$; it is an inner product when moreover $\langle v, v \rangle = 0$ only for $v = 0$.

Seminorm {tags}`math, linear algebra`
: For a {term}`semi-inner product` on a {term}`real vector space` $V$ and $v \in V$, the seminorm of $v$ is $\|v\| := \sqrt{\langle v, v \rangle}$ ({term}`square root`).

Sequence {tags}`math, real analysis`
: A sequence is a {term}`family` $(a_n)_{n \in \mathbb N}$ indexed by the {term}`natural numbers <Natural number>`; a sequence of elements of a {term}`set <Set>` $X$ is a {term}`function` $\mathbb N \to X$, and it is a sequence of elements of a {term}`subset` $A$ of $X$ when $a_n \in A$ for every $n \in \mathbb N$.

Set {tags}`math`
: A set is a collection of objects, its elements; $a \in A$ says that $a$ is an element of the set $A$.

Set in Lean {tags}`math, type theory`
: For a type $\alpha$, `Set α` is the structure with one field, `Mem : α → Prop`, and the constructor `ofPred`. For a set $s$, $a \in s$ stands for `s.Mem a`, and `ofPred p` is written `{x | p x}`.

Set in ZFC {tags}`math, set theory`
: A set is an object of ZFC, that is, a value of the variables of its {term}`formulas <Formula in ZFC>`. For sets $x$ and $y$, the formula $x \in y$ says that $x$ is an element of $y$.

Set-builder notation in ZFC {tags}`math, set theory`
: For a {term}`set <Set in ZFC>` $A$ and a {term}`formula <Formula in ZFC>` $\varphi(x)$, $\{x \in A : \varphi(x)\}$ is the set $B$ with $x \in B \leftrightarrow (x \in A \land \varphi(x))$ for every $x$ ({term}`biconditional <Biconditional in ZFC>`).

Setoid in Lean {tags}`math, lean-lang, type theory`
: A setoid on a type $\alpha$ is a relation on $\alpha$, written $a \approx b$, together with a proof that it is an equivalence relation: $x \approx x$ for every $x$, $x \approx y$ implies $y \approx x$, and $x \approx y$ and $y \approx z$ imply $x \approx z$. In Lean it is the class `Setoid α`, whose field `r : α → α → Prop` is the relation and whose field `iseqv` is the proof.

Sigma-algebra {tags}`math, measure theory`
: For a {term}`set <Set>` $\Omega$, a σ-algebra on $\Omega$ is a set $\mathcal F$ of {term}`subsets <Subset>` of $\Omega$ such that $\Omega \in \mathcal F$, $\Omega \setminus A \in \mathcal F$ for every $A \in \mathcal F$ ({term}`difference`), and $\bigcup_{n \in \mathbb N} A_n \in \mathcal F$ for every family $(A_n)_{n \in \mathbb N}$ of elements of $\mathcal F$ ({term}`indexed union`, {term}`natural numbers <Natural number>`).

Sigma-finite measure {tags}`math, measure theory`
: A {term}`measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$ is σ-finite when some {term}`family` $(E_n)_{n \in \mathbb N}$ of elements of $\mathcal F$ has {term}`union <Indexed union>` $\Omega$ and $\mu(E_n) < \infty$ for every $n$.

Simple function {tags}`math, measure theory`
: For a {term}`measurable space` $(\Omega, \mathcal F)$, a function $s : \Omega \to \mathbb R$ is simple when its {term}`range` $\operatorname{ran} s$ is a {term}`finite set` and the {term}`preimage` $s^{-1}[\{a\}]$ of the {term}`singleton` of each $a \in \operatorname{ran} s$ is an element of $\mathcal F$.

Sine {tags}`math, real analysis`
: The sine is the function $\sin : \mathbb R \to \mathbb R$ with $\sin(x) := \sum_{n = 0}^\infty (-1)^n \frac{x^{2n + 1}}{(2n + 1)!}$ for every {term}`real number` $x$ ({term}`sum of a series`, {term}`factorial`, {term}`power`).

Singleton {tags}`math`
: For an element $a$ of a {term}`set <Set>` $A$, the singleton of $a$ is $\{a\} := \{x \in A : x = a\}$.

Singleton in Lean {tags}`math, type theory`
: For $a : \alpha$, the {term}`set <Set in Lean>` `{a} := {x | x = a}`, with {term}`equality <Equality in Lean>`.

Singleton in ZFC {tags}`math, set theory`
: For a {term}`set <Set in ZFC>` $a$, $\{a\} := \{a, a\}$ ({term}`pair set <Pair set in ZFC>`).

Singular value {tags}`math, linear algebra`
: For a {term}`matrix` $A \in \mathbb R^{m \times n}$, a singular value of $A$ is a number $\sqrt{\lambda}$ for an {term}`eigenvalue` $\lambda$ of $A^\top A$ ({term}`matrix transpose`, {term}`square root`).

Span {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $v_1, \ldots, v_k \in \mathbb R^n$, their span is the set $\operatorname{span}(v_1, \ldots, v_k) := \{x \in \mathbb R^n : x = \sum_{j = 1}^k c_j v_j \text{ for some real numbers } c_1, \ldots, c_k\}$ of their {term}`linear combinations <Linear combination>`.

Span in a vector space {tags}`math, linear algebra`
: For elements $v_1, \ldots, v_k$ of a {term}`real vector space` $V$, their span is the set of the $x \in V$ with $x = \sum_{j = 1}^k c_j v_j$ for some real numbers $c_1, \ldots, c_k$ ({term}`linear combination in a vector space`).

Square root {tags}`math, real analysis`
: For a {term}`real number` $a$ with $0 \le a$, the square root $\sqrt a$ of $a$ is the real number $b$ with $0 \le b$ and $b^2 = a$ ({term}`power`).

Square-integrable function {tags}`math, measure theory`
: For a {term}`probability measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$, a {term}`measurable function` $X : \Omega \to \mathbb R$ is square-integrable, written $X \in L^2(\mu)$, when the function $X^2 : \omega \mapsto X(\omega)^2$ ({term}`power`) has $\int X^2 \, d\mu < \infty$ ({term}`Lebesgue integral`, {term}`order <Extended nonnegative real order>`).

Stacked vector {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $x \in \mathbb R^m$ and $y \in \mathbb R^n$, the stacked vector $\begin{bmatrix} x \\ y \end{bmatrix}$ is the vector in $\mathbb R^{m + n}$ whose $i$-th coordinate is $x_i$ for $i \le m$, and whose $(m + j)$-th coordinate is $y_j$ for $j \in \{1, \ldots, n\}$.

Standard basis vector {tags}`math, linear algebra`
: For a {term}`natural number` $n$ and $i \in \{1, \ldots, n\}$, the standard basis vector $e_i$ is the {term}`vector` in $\mathbb R^n$ with coordinates $(e_i)_j := \delta_{ij}$ ({term}`Kronecker delta`).

Standard deviation {tags}`math, probability theory`
: For a {term}`probability measure` $\mu$ and a {term}`square-integrable function` $X$, the standard deviation of $X$ is $\sqrt{\operatorname{Var}_\mu(X)}$ ({term}`variance`, {term}`square root`).

Stipulative definition {tags}`math, logic`
: A {term}`definition` that assigns a meaning by decision, without necessarily claiming that the meaning agrees with common use of the {term}`definiendum`.

Strict order {tags}`math`
: For a {term}`partial order` $\le$ on a set $A$ and elements $a, b \in A$, $a < b :\Leftrightarrow (a \le b \text{ and } a \neq b)$.

Strict ordered ring in Lean {tags}`math, type theory`
: For a {term}`commutative ring <Commutative ring in Lean>` $\alpha$ with a {term}`partial order <Partial order in Lean>`, `IsStrictOrderedRing α` is the class of proofs of these laws, for all $a, b, c : \alpha$: $a \le b \to a + c \le b + c$ and $a \le b \to c + a \le c + b$; $a + b \le a + c \to b \le c$ and $b + a \le c + a \to b \le c$; $0 \le 1$; $\exists\,a\,b, a \ne b$ (an {term}`existential quantifier <Existential quantifier in Lean>`, with the {term}`inequality <Inequality in Lean>`); $0 < a \to b < c \to a \cdot b < a \cdot c$; and $0 < c \to a < b \to a \cdot c < b \cdot c$.

Strict total order in ZFC {tags}`math, set theory`
: A {term}`relation <Relation in ZFC>` $<$ on a set $A$ is a strict total order when, for all $a, b, c \in A$: $a < a$ is false; $a < b$ and $b < c$ imply $a < c$; and $a < b$, $a = b$ or $b < a$.

Strictly increasing function {tags}`math, real analysis`
: For a {term}`subset` $S$ of $\mathbb R$, a function $f : S \to \mathbb R$ is strictly increasing when $f(s) < f(t)$ for all $s, t \in S$ with $s < t$.

Subsequence {tags}`math, real analysis`
: For a {term}`sequence` $(a_n)_{n \in \mathbb N}$, a subsequence of it is a sequence $(a_{k(j)})_{j \in \mathbb N}$ for a function $k : \mathbb N \to \mathbb N$ with $k(j) < k(j + 1)$ for every $j \in \mathbb N$ ({term}`natural number`).

Subset {tags}`math`
: A subset of a {term}`set <Set>` $X$ is a set $S$ of elements of $X$, written $S \subseteq X$. For subsets $S$ and $T$ of $X$, $S \subseteq T$ when every element of $S$ is an element of $T$.

Subset in Lean {tags}`math, type theory`
: For {term}`sets <Set in Lean>` $s$ and $t$ of elements of $\alpha$, $s \subseteq t$ when $x \in s \to x \in t$ for every $x : \alpha$.

Subset in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $x$ and $y$, $x \subseteq y :\Leftrightarrow \forall z\,(z \in x \to z \in y)$, read "$x$ is a subset of $y$" ({term}`universal quantifier <Universal quantifier in ZFC>`, {term}`implication <Implication in ZFC>`).

Subspace {tags}`math, linear algebra`
: A {term}`subset` $V$ of $\mathbb R^n$ is a subspace when $0 \in V$, and $x + y \in V$ and $c x \in V$ for all $x, y \in V$ and every real number $c$ ({term}`vector sum`, {term}`scalar multiple of a vector`).

Subtraction {tags}`math`
: For elements $a$ and $b$ of a {term}`commutative ring`, $a - b := a + (-b)$.

Subtype in Lean {tags}`math, lean-lang, type theory`
: For a predicate $p : \alpha \to \mathrm{Prop}$, the subtype `{x : α // p x}` (Lean's `Subtype p`) is the structure with the fields `val : α` and `property : p val`. Its elements are the pairs `⟨a, h⟩` of an $a : \alpha$ and a proof $h$ of $p\,a$.

Successor in ZFC {tags}`math, number systems, set theory`
: The successor of a {term}`set <Set in ZFC>` $x$ is $S(x) := x \cup \{x\}$ ({term}`union <Union of two sets in ZFC>`, {term}`singleton <Singleton in ZFC>`).

Sum below a natural number in ZFC {tags}`math, set theory`
: For a {term}`natural number <Natural number in ZFC>` $n$ and a {term}`function <Function in ZFC>` $g : \mathbb N \to R$ to a {term}`commutative ring <Commutative ring in ZFC>` $R$, the sum $\sum_{i < n} g(i)$ is defined by recursion on $n$: $\sum_{i < 0} g(i) := 0$ and $\sum_{i < n + 1} g(i) := \sum_{i < n} g(i) + g(n)$ ({term}`addition on ℕ <Natural number addition in ZFC>`).

Sum elimination in Lean {tags}`math, lean-lang, type theory`
: For functions $f : \alpha \to \gamma$ and $g : \beta \to \gamma$, `Sum.elim f g := Sum.rec f g`, the function on the {term}`sum type <Sum type in Lean>` `α ⊕ β` that the recursor builds from $f$ and $g$.

Sum of a series {tags}`math, real analysis`
: For a {term}`sequence` $(a_n)_{n \in \mathbb N}$ of {term}`real numbers <Real number>` with a {term}`convergent series`, the sum of its series is $\sum_{n = 0}^\infty a_n := \lim_{N \to \infty} s_N$, the {term}`limit <Limit of a sequence>` of its {term}`partial sums <Partial sum>` $s_N$.

Sum of finite types in Lean {tags}`math, linear algebra, type theory`
: For {term}`finite types <Finite type in Lean>` $\alpha$ and $\beta$, Mathlib's instance makes the {term}`sum type <Sum type in Lean>` `α ⊕ β` a finite type whose finite set of all elements is `univ.disjSum univ` ({term}`disjoint sum of finite sets <Disjoint sum of finite sets in Lean>`), with a proof of `complete`.

Sum over a finite set in Lean {tags}`math, linear algebra, type theory`
: For a {term}`finite set <Finite set in Lean>` $s$ of elements of $\iota$ and a function $f : \iota \to \alpha$ to a {term}`commutative ring <Commutative ring in Lean>` $\alpha$, the sum `∑ i ∈ s, f i` (Mathlib's `Finset.sum s f`) is `(map f s.val).sum`, the {term}`multiset sum <Multiset sum in Lean>` of the {term}`multiset map <Multiset map in Lean>`. For a {term}`finite type <Finite type in Lean>` $\iota$, `∑ i, f i` stands for `∑ i ∈ Finset.univ, f i`.

Sum type in Lean {tags}`math, lean-lang, linear algebra, type theory`
: For types $\alpha$ and $\beta$, `α ⊕ β` (Lean's `Sum α β`) is the inductive type with the constructors `inl : α → α ⊕ β` and `inr : β → α ⊕ β`. The kernel adds the recursor `Sum.rec`, with `Sum.rec f g (inl a) ≡ f a` and `Sum.rec f g (inr b) ≡ g b`.

Supremum {tags}`math, real analysis`
: For a {term}`nonempty <Nonempty set>` {term}`subset` $S$ of $\mathbb R$ that is {term}`bounded above`, the supremum $\sup S$ of $S$ is its {term}`least upper bound`.

Symmetric matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $A$ is symmetric when $A^\top = A$ ({term}`matrix transpose`).

Tautology in ZFC {tags}`math, logic, set theory`
: A {term}`formula <Formula in ZFC>` is a tautology when it is true for every assignment of *true* or *false* to its parts of the forms $x \in y$ and $\exists x\,\varphi$, where $\lnot\varphi$ is true exactly when $\varphi$ is false, and $\varphi \land \psi$ is true exactly when $\varphi$ and $\psi$ are both true.

Theorem node {tags}`math, logic`
: A node of a {term}`dependency graph` which asserts a proposition. 

Trace {tags}`math, linear algebra`
: For an $n \times n$ {term}`matrix` $A$, the trace of $A$ is the real number $\operatorname{tr} A := \sum_{i = 1}^n A_{ii}$ ({term}`finite sum`).

True in Lean {tags}`math, lean-lang, logic, type theory`
: The proposition `True` is the inductive type with the single constructor `True.intro : True`.

Unbiased estimator {tags}`math, probability theory, kalman filtering`
: For a family $(p_x)_{x \in \mathbb R^n}$ of {term}`probability densities <Probability density>` on $\mathbb R^m$, an unbiased estimator of $x$ is a Borel measurable function $T : \mathbb R^m \to \mathbb R^n$ such that, for every $x$, each coordinate of $T$ times $p_x$ is {term}`integrable <Integrable function>` with an integrable square, and $\int T(y) \, p_x(y) \, dy = x$, coordinate by coordinate ({term}`integral of an integrable function`, {term}`Lebesgue measure`).

Unbiased linear estimator {tags}`math, kalman filtering`
: For a {term}`linear model` $y = A x + n$ with $A \in \mathbb R^{m \times n}$, an unbiased linear estimator of $x$ is a random vector $K y$ for a {term}`matrix` $K \in \mathbb R^{n \times m}$ with $K A = I_n$ ({term}`identity matrix`, {term}`matrix multiplication`).

Uncorrelated random vectors {tags}`math, probability theory`
: {term}`Random vectors <Random vector>` $X$ and $Y$ with {term}`square-integrable <Square-integrable function>` coordinates are uncorrelated when their {term}`cross-covariance matrix` $\operatorname{Cov}(X, Y)$ is a {term}`zero matrix`.

Uncountable set {tags}`math, real analysis`
: A {term}`set <Set>` is uncountable when it is not a {term}`countable set`.

Uniform convergence {tags}`math, real analysis`
: For a {term}`set <Set>` $S$, a {term}`sequence` $(f_n)_{n \in \mathbb N}$ of functions $S \to \mathbb R$ converges uniformly to a function $f : S \to \mathbb R$ when for every real number $\varepsilon > 0$ some $N \in \mathbb N$ has $|f_n(x) - f(x)| < \varepsilon$ for every $n \ge N$ and every $x \in S$ ({term}`absolute value`).

Uniformly continuous function {tags}`math, real analysis`
: For a {term}`subset` $S$ of $X$, a function $f : S \to Y$, where each of $X$ and $Y$ is $\mathbb R$ or some $\mathbb R^n$ ({term}`Euclidean space`), is uniformly continuous when for every real number $\varepsilon > 0$ some real number $\delta > 0$ has $d(f(x), f(y)) < \varepsilon$ for all $x, y \in S$ with $d(x, y) < \delta$ ({term}`Euclidean distance`).

Union {tags}`math`
: For {term}`subsets <Subset>` $A$ and $B$ of a {term}`set <Set>` $X$, the union of $A$ and $B$ is $A \cup B := \{x \in X : x \in A \text{ or } x \in B\}$.

Union in Lean {tags}`math, type theory`
: For {term}`sets <Set in Lean>` $s$ and $t$ of elements of $\alpha$, $s \cup t :=$ `{x | x ∈ s ∨ x ∈ t}`, with {term}`disjunction <Disjunction in Lean>`.

Union of two sets in ZFC {tags}`math, set theory`
: For {term}`sets <Set in ZFC>` $A$ and $B$, $A \cup B := \bigcup\{A, B\}$ ({term}`union set <Union set in ZFC>`, {term}`pair set <Pair set in ZFC>`).

Union set in ZFC {tags}`math, set theory`
: For a {term}`set <Set in ZFC>` $A$, the union $\bigcup A$ is the set $U$ with $x \in U \leftrightarrow \exists y\,(x \in y \land y \in A)$ for every $x$ ({term}`biconditional <Biconditional in ZFC>`).

Unique existence in ZFC {tags}`math, logic, set theory`
: For a {term}`formula <Formula in ZFC>` $\varphi(x)$, $\exists! x\,\varphi(x) :\Leftrightarrow \exists x\,(\varphi(x) \land \forall y\,(\varphi(y) \to y = x))$, read "exactly one $x$ has $\varphi(x)$" ({term}`equality <Equality in ZFC>`, {term}`implication <Implication in ZFC>`).

Unit type in Lean {tags}`math, lean-lang, type theory`
: The type `Unit` is `PUnit` in the universe `Type`: the structure with no fields, whose constructor `PUnit.unit` is written `()`.

Universal quantifier in ZFC {tags}`math, logic, set theory`
: For a {term}`formula <Formula in ZFC>` $\varphi$ and a variable $x$, $\forall x\,\varphi :\Leftrightarrow \lnot\exists x\,\lnot\varphi$, read "for every $x$, $\varphi$".

Upper bound {tags}`math`
: For a {term}`subset` $S$ of a set $A$ with a {term}`partial order` $\le$, an upper bound of $S$ is an element $u \in A$ with $s \le u$ for every $s \in S$.

Upper bounds in Lean {tags}`math, type theory`
: In a {term}`partial order <Partial order in Lean>` $\alpha$, the upper bounds of a {term}`set <Set in Lean>` $s$ form the set `upperBounds s := {x | ∀ a, a ∈ s → a ≤ x}`.

Upper sum {tags}`math, real analysis`
: For a function $f : [a, b] \to \mathbb R$ whose {term}`image` is a {term}`bounded set` and a {term}`partition <Partition of an interval>` $P = (t_0, \ldots, t_n)$ of $[a, b]$, the upper sum of $f$ for $P$ is $U(f, P) := \sum_{i = 1}^n M_i \, (t_i - t_{i - 1})$, where $M_i$ is the {term}`supremum` of the values of $f$ on $[t_{i - 1}, t_i]$ ({term}`finite sum`).

Upper triangular matrix {tags}`math, linear algebra`
: For a {term}`natural number` $n$, an $n \times n$ {term}`matrix` $U$ is upper triangular when $U_{ij} = 0$ for all $i, j \in \{1, \ldots, n\}$ with $j < i$.

Variance {tags}`math, probability theory, kalman filtering`
: For a {term}`probability measure` $\mu$ and a {term}`square-integrable function` $X$, the variance of $X$ is $\operatorname{Var}_\mu(X) := \int (X - E_\mu X)^2 \, d\mu$ ({term}`Lebesgue integral`, {term}`mean`, {term}`power`), the integral of the function $\omega \mapsto (X(\omega) - E_\mu X)^2$.

Vector {tags}`math, linear algebra`
: For a {term}`natural number` $n$, a vector in $\mathbb R^n$ is an element $x$ of the {term}`Euclidean space` $\mathbb R^n$, written as the column $\begin{bmatrix} x_1 \\ \vdots \\ x_n \end{bmatrix}$ of its coordinates.

Vector difference {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $x, y \in \mathbb R^n$, the difference $x - y$ is the vector in $\mathbb R^n$ with coordinates $(x - y)_i := x_i - y_i$ ({term}`subtraction`).

Vector sum {tags}`math, linear algebra`
: For {term}`vectors <Vector>` $x, y \in \mathbb R^n$, the sum $x + y$ is the vector in $\mathbb R^n$ with coordinates $(x + y)_i := x_i + y_i$.

Weighted least-squares estimate {tags}`math, kalman filtering`
: For a {term}`matrix` $A \in \mathbb R^{m \times n}$, a {term}`positive definite matrix` $R \in \mathbb R^{m \times m}$ and a vector $y \in \mathbb R^m$, the weighted least-squares estimate is $\operatorname{argmin}_{\xi \in \mathbb R^n} (y - A\xi)^\top R^{-1} (y - A\xi)$, when that function of $\xi$ has exactly one {term}`minimizer` ({term}`bilinear form`, {term}`inverse matrix`).

Well-Founded {tags}`math, kinesiology, logic`
: (Of a structure of dependencies) every chain which follows its dependencies from one item to the next comes to an end.

Well-founded recursion in Lean {tags}`math, lean-lang, type theory`
: For a proof $w$ that a relation $r$ on a type $\alpha$ is {term}`well founded <Well-founded relation in Lean>`, a type $C\,x$ for each $x : \alpha$, and $F : (x : \alpha) \to ((y : \alpha) \to r\,y\,x \to C\,y) \to C\,x$, the value `WellFounded.fix w F x : C x` is defined by the recursor `Acc.rec` of {term}`accessibility <Accessibility in Lean>`, on the proof of `Acc r x` that $w$ gives: at each $x$ it applies $F$ to the values at all $y$ with $r\,y\,x$.

Well-founded relation in Lean {tags}`math, lean-lang, type theory`
: A relation $r$ on a type $\alpha$ is well founded, `WellFounded r`, when every element of $\alpha$ is {term}`accessible <Accessibility in Lean>` for $r$: `WellFounded r` is the inductive proposition with the single constructor `WellFounded.intro : (∀ a, Acc r a) → WellFounded r`.

White noise {tags}`math, probability theory, kalman filtering`
: A white noise sequence in $\mathbb R^n$ is a family $(w_k)_{k \in \mathbb N}$ of {term}`random vectors <Random vector>` in $\mathbb R^n$ with {term}`square-integrable <Square-integrable function>` coordinates such that $E w_k = 0$ for every $k$ and $w_k$ and $w_l$ are {term}`uncorrelated <Uncorrelated random vectors>` for all $k \neq l$ ({term}`mean vector`).

Zero matrix {tags}`math, linear algebra`
: For {term}`natural numbers <Natural number>` $m$ and $n$, the zero matrix $0_{m \times n}$, also written $0$, is the $m \times n$ {term}`matrix` with entries $(0_{m \times n})_{ij} := 0$.
:::
