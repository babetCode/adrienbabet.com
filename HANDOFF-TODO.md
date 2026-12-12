# TODO: build ℝ as Mathlib does, on `sites/math/reals.md`

Your task: make a new page, `sites/math/reals.md`, with a dependency graph (a DAG) that builds the real numbers ℝ **the way Mathlib does**. Start from the Lean 4 kernel and go up to Mathlib's `Real` with its instances. Use no Mathlib results and no tactics as black boxes. The graph should show *how you would get to where Mathlib is*. It continues a series: two finished diagrams already do this for ℤ and ℚ. Copy them closely.

- ℤ: `static/data/math/integers.mmd`, shown on `sites/math/integers.md`
- ℚ: `static/data/math/rationals.mmd`, shown on `sites/math/rationals.md`
- Widget: `static/widgets/mermaid/`, which draws a `.mmd` file with zoom, pan, Fit and dark mode.

Read `CLAUDE.md`, `STYLEGUIDE.md` (especially "Big diagrams" and "Data files"), both finished `.mmd` files and both pages before you start.

## Where it goes

Write the diagram to `static/data/math/reals.mmd`. Data files are organised by book, so every math diagram lives in `static/data/math/`.

Don't confuse it with `static/data/math/reals-zfc.mmd`. That's an older ℝ diagram, built from ¬, ∧, ∃ and ∈ in ZF set theory. It's shown on `sites/math/diagram.md`, which isn't in the table of contents, so it isn't built. Leave both files as they are.

## What the user wants

These rules come from the user's feedback on the ℤ and ℚ diagrams:

- **The caption says "Building $\mathbb R$ as Mathlib does."** Then say what Mathlib does to `Real`. Give the same primitives and arrow legend as `integers.md` and `rationals.md`, and link back to the [rationals](rationals.md) page.
- **The only nodes accepted without a definition or proof are true primitives and axioms.** Recursors aren't nodes. Each inductive type's kernel-generated recursor, with its ι-rules, goes inside the type's own `defn` node ("the kernel adds X.rec, with …"). Proofs follow our own route, not Lean's simp-based proofs.
- **Every node must be wide enough for its text.** The widget never wraps a label, so break long lines yourself with `<br/>`. The test measures this.
- **Subgraph titles must be readable**, both at subgraph scale and from the whole-diagram view. The widget sizes and places them, and the test checks them. You shouldn't need to touch the widget. If a check fails, fix the widget generally, as was done for title collisions, not this one diagram.

## The foundation, and where ℝ differs from ℤ and ℚ

**The primitives so far** are the Lean kernel: `Sort u`, `(x : α) → β x`, `inductive`, and `≡` (definitional equality, including proof irrelevance). ℤ and ℚ needed **no axioms**.

**ℝ will need more.** Verify every one of these points yourself; don't take them on trust.

- **`Quot` is built into the kernel.** `Quot`, `Quot.mk`, `Quot.lift` and `Quot.ind` are not an inductive type, so `Quot` is probably a fifth primitive, along with its computation rule `Quot.lift f h (Quot.mk r a) ≡ f a`.
- **`Setoid` and `Quotient`** are core definitions on top of `Quot`.
- **Mathlib's ℝ is noncomputable.** Expect these axiom nodes (`[/"…"/]`, class `axiom`):
  - **`Quot.sound`**: equal values in a quotient. Needed for every law proved on ℝ.
  - **`propext`**, and **`Classical.choice`**: `Classical.em` follows from these and `funext`, which is itself a theorem from `Quot.sound`. Classical reasoning enters through:
    - the inverse on the Cauchy completion (`if h : LimZero f then 0 else …`)
    - the decidability fields of `LinearOrder ℝ`
    - `sSup` in the completeness instance
- **Use only the axioms that are needed, and say which.** If one turns out to be unnecessary, leave it out. Say in the caption that these are the only axioms, and what each one is for.

**A sketch of Mathlib's route, from memory. Check each line against mathlib4 master:**

- `structure Real where ofCauchy :: cauchy : CauSeq.Completion.Cauchy (abs : ℚ → ℚ)`, in `Mathlib/Data/Real/Basic.lean`.
- `CauSeq.Completion.Cauchy abv := Quotient (CauSeq.equiv)`, in `Mathlib/Algebra/Order/CauSeq/Completion.lean`. Here `f ≈ g ↔ LimZero (f − g)`.
- `CauSeq β abv := {f : ℕ → β // IsCauSeq abv f}`, with `IsCauSeq abv f := ∀ ε > 0, ∃ i, ∀ j ≥ i, abv (f j − f i) < ε`. Both are in `Mathlib/Algebra/Order/CauSeq/Basic.lean`, along with:
  - `LimZero`, `Pos` (`∃ K > 0, ∃ i, ∀ j ≥ i, K ≤ f j`) and `<`
  - the class `IsAbsoluteValue`
- `|a|` on ℚ, from the lattice structure that `LinearOrder ℚ` gives (`a ⊔ −a`).
- The operations on ℝ are `private irreducible_def`s that lift the operations on the completion.
  - The order is defined as `x < y` lifted from `CauSeq.lt`, and `x ≤ y :⇔ x < y ∨ x = y`.
- The instances on ℝ: `Real.commRing`, the partial and linear orders, `IsStrictOrderedRing ℝ`, the field (or division ring) instance, and `ConditionallyCompleteLinearOrder ℝ` in `Mathlib/Data/Real/Archimedean.lean`.

**A suggested goal.** Completeness is what separates ℝ from ℚ, so include it. Change the goal if Mathlib's current instance names differ:

`R{{"ℝ in Mathlib := Real with instances<br/>Field ℝ, LinearOrder ℝ, IsStrictOrderedRing ℝ,<br/>ConditionallyCompleteLinearOrder ℝ"}}`

**Reuse the ℚ diagram whole.** `IsCauSeq` needs ℚ as an ordered field, so the instance nodes of `rationals.mmd` become dependencies here: `INST_RING`, `INST_FIELD`, `INST_ORD` and `THM_QSOR`. Keep those and everything beneath them, and drop the `Q` goal node.

New layers go above the ℚ layers, from the top down:

1. Mathlib: instances on ℝ
2. Mathlib: algebra, order and completeness classes, adding `ConditionallyCompleteLinearOrder`, `sSup`/`sInf`, bounds, `Set`, and lattice `⊔`/`⊓` as needed
3. ℝ: Real
4. Cauchy sequences and their completion
5. the ℚ layers as they are now
6. Quotients and classical logic, which holds `Quot`-based definitions plus the axioms (or fold these into the existing logic layer)
7. Primitives

Expect roughly 150 nodes and 1000 edges. That's fine: the widget's limit is 5000 edges, and the ℚ diagram's 108 nodes and 767 edges draw well.

## How to check facts

- **Lean core:** Lean v4.36.0 is installed at `~/.elan/bin/lean`.
  - Write a scratch `.lean` file and run `#print Name` and `#print axioms Name`.
  - Core lemma proofs often show `propext`, `Classical.choice` and `Quot.sound` under `#print axioms` only because they use `simp`. That doesn't mean our route needs those axioms.
- **Mathlib** is not installed locally. The user offered to install it, but fetching the source has been enough.
  - Read files from `https://raw.githubusercontent.com/leanprover-community/mathlib4/master/…` with the `web-fetch` agent.
  - Ask it for the exact definitions you need, verbatim.
- **Never put the user's name, email or other personal details in a request to an outside service.**

## The graph's rules

### Node kinds

Every node gets exactly one `class`:

| class | shape | what it is |
|---|---|---|
| `goal` | `{{"…"}}` hexagon | the concept being built; exactly one |
| `defn` | `["…"]` rectangle | a definition: its label shows the definiens |
| `thm` | `(["…"])` rounded | a theorem or lemma |
| `axiom` | `[/"…"/]` slanted | an unproved premise |
| `prim` | `(("…"))` circle | a primitive; has no outgoing edges |

### Edge kinds

Edges point from a node to what it depends on.

- **Definitional, `-->`**: to every `defn` or `prim` that appears in the node's statement or definiens.
  - A definition by recursion takes a solid edge to its type's node, which holds the recursor.
  - A theorem whose proof uses only the recursor (induction) has solid edges only.
- **Justificational, `-.->`**: to every `thm` or `axiom` that makes the node legitimate (existence, uniqueness, well-definedness), or that its proof uses.
  - A term used only inside a proof is not a dependency. Link the lemma or axiom the proof invokes instead.

### Invariants

The validator below checks all of these:

- one goal, and every node reachable from it
- no cycles
- primitives have no outgoing edges, and every other node has at least one
- solid edges go only to `defn` or `prim` nodes, and dashed edges only to `thm` or `axiom` nodes
- no duplicate edges, and every edge's endpoints are defined

### Traps

- **A justification must not mention what it justifies.** If definition `D` is justified by lemma `L`, and `L` states something about `D`, you get the cycle `D -.-> L --> D`. State `L` in terms of `D`'s definiens instead.
  - Lifting an operation to a quotient is exactly this case. Write "f ≈ f′ → g ≈ g′ → f + g ≈ f′ + g′ on Cauchy sequences", not "+ on ℝ is well defined".
- **A Mathlib class can mention the type you're building.** For example, `Field` has `ratCast : ℚ → K`, so the class depends on core `Rat`. That's fine as long as no cycle results.
- **Keep every direct edge.** Hubs like `EQ`, `PI` and `INT` make many edges. Don't reduce them away.

## Mermaid conventions

- **Header:** start with `%%` comment lines saying what the diagram is, what the two arrow styles mean, and which axioms it uses. Then `flowchart TB`.
- **IDs:** uppercase letters and `_` only, no digits.
  - Define each node on its own indented line inside a `subgraph ID["Title"] … end`.
  - List the layers from the goal down to the primitives.
- **Edges:** group by source with `&`, with solid and dashed edges on separate lines and a `%%` comment per layer.
- **Labels:** always in double quotes, in Unicode, not LaTeX.
  - Write `#lt;` and `#gt;` for < and >, and `<br/>` for a line break.
  - No `|`, `;` or `"` inside a label.
- **Styling:** end with the same `classDef` block as the other `.mmd` files, then one `class ID1,ID2,… kind` line per kind.
- **Layout:** leave Mermaid's default ELK layout alone.

## Steps

1. **Gather the facts:** fetch Mathlib's definitions of `Real`, `CauSeq` and its completion, the ℝ instances, and the classes they fill in. Check the core `Quot`/`Quotient` facts with `#print`.
2. **Draft from the top down.** For each node, list what its statement uses and what justifies it, then repeat until everything ends at the primitives and axioms.
3. **Write the `.mmd` file** and run the validator until it prints `OK`.
4. **Create `sites/math/reals.md`.** Use the same figure markup as `rationals.md`: `:label: fig-reals-dag`, the anywidget directive with `src` and a one-sentence `label` for screen readers, then the caption. Add `- file: reals.md` after `rationals.md` in `sites/math/myst.yml`.
5. **Preview it.** Start your own `make dev BOOKS=math` in the background, and stop only that process when you're done.
   - The site is at http://localhost:8000/math/reals.
   - Zoom into some nodes in light and dark mode.
6. **Run `make check`** with `make dev` and `make serve` stopped. It needs internet, because the widget loads Mermaid and panzoom from jsDelivr.
   - Nothing needs wiring up. `tests/check.mjs` finds every page in the crawl and checks every Mermaid widget it meets against the `.mmd` file that widget loads.
   - Report the pass/fail summary. The last run gave 127 passed, 0 failed.
7. **Commit only if the user asks.**

## Environment notes

- **Node is not on PATH.** Run `export PATH=/home/goper/.local/share/myst/24.0.0/bin:$PATH` before `make check`, `make dev` or the validator.
- **The Bash tool runs zsh**, so `/dev/tcp` port tests don't work. Probe a port with Node's `net.connect`.
- **`make check` takes several minutes.** Run it in the background and write its output to a log.

## Validator

Save this to a scratch file, not the repo. Run it as `node check-dag.mjs path/to/diagram.mmd`. On `rationals.mmd` it prints:

```
108 nodes (4 prim, 71 defn, 32 thm, 0 axiom, 1 goal), 767 edges (600 definitional, 167 justificational)
OK: a well-founded DAG from the goal down to the primitives
```

```js
#!/usr/bin/env node
// Checks a dependency-diagram .mmd file: node check-dag.mjs path/to/diagram.mmd
import { readFileSync } from 'node:fs';

const text = readFileSync(process.argv[2], 'utf8');
const lines = text.split('\n').map((l) => l.replace(/%%.*$/, ''));
const nodes = new Map();                    // id -> label
const kind = new Map();                     // id -> class (prim, defn, thm, axiom, goal)
const edges = [];                           // { from, to, type: 'def' | 'just' }
const errors = [];

for (const line of lines) {
  const def = line.match(/^\s+([A-Z][A-Z0-9_]*)\s*(\(\(|\(\[|\[\/|\{\{|\[|\()"(.*)"/);
  if (def) {
    if (nodes.has(def[1])) errors.push(`node ${def[1]} defined twice`);
    nodes.set(def[1], def[3]);
    continue;
  }
  const edge = line.match(/^\s*([A-Z][A-Z0-9_]*)\s*(-->|-\.->)\s*(.+)$/);
  if (edge) {
    for (const to of edge[3].split('&').map((s) => s.trim())) edges.push({ from: edge[1], to, type: edge[2] === '-->' ? 'def' : 'just' });
    continue;
  }
  const cls = line.match(/^\s*class\s+([A-Z0-9_,]+)\s+(\w+)\s*$/);
  if (cls) for (const id of cls[1].split(',')) kind.set(id, cls[2]);
}

const KINDS = ['prim', 'defn', 'thm', 'axiom', 'goal'];
for (const id of nodes.keys()) if (!KINDS.includes(kind.get(id))) errors.push(`node ${id} has no class (one of ${KINDS.join(', ')})`);
for (const id of kind.keys()) if (!nodes.has(id)) errors.push(`class names undefined node ${id}`);
const seen = new Set();
for (const e of edges) {
  for (const end of [e.from, e.to]) if (!nodes.has(end)) errors.push(`edge ${e.from} → ${e.to} uses undefined node ${end}`);
  const key = `${e.from}>${e.to}`;
  if (seen.has(key)) errors.push(`duplicate edge ${e.from} → ${e.to}`);
  seen.add(key);
  if (e.from === e.to) errors.push(`self-loop on ${e.from}`);
  if (e.type === 'just' && !['thm', 'axiom'].includes(kind.get(e.to))) errors.push(`dashed edge ${e.from} -.-> ${e.to}: justifications must be theorems, lemmas or axioms`);
  if (e.type === 'def' && !['defn', 'prim'].includes(kind.get(e.to))) errors.push(`solid edge ${e.from} --> ${e.to}: definitional dependencies must be definitions or primitives`);
}

const out = new Map([...nodes.keys()].map((id) => [id, []]));
for (const e of edges) if (out.has(e.from)) out.get(e.from).push(e.to);
for (const [id, deps] of out) {
  if (kind.get(id) === 'prim' && deps.length) errors.push(`primitive ${id} depends on ${deps.join(', ')}`);
  if (kind.get(id) !== 'prim' && !deps.length) errors.push(`${id} depends on nothing but is not a primitive`);
}

// Acyclic: depth-first search, reporting the first cycle found (fix it, then rerun).
const state = new Map(); // 1 visiting, 2 done
const stack = [];
let cycle = false;
const visit = (id) => {
  if (state.get(id) === 2 || cycle) return;
  if (state.get(id) === 1) return (cycle = true), errors.push(`cycle: ${[...stack.slice(stack.indexOf(id)), id].join(' → ')}`);
  state.set(id, 1); stack.push(id);
  for (const to of out.get(id) || []) visit(to);
  stack.pop(); state.set(id, 2);
};
for (const id of nodes.keys()) visit(id);

// One goal, and everything is reachable from it.
const goals = [...nodes.keys()].filter((id) => kind.get(id) === 'goal');
if (goals.length !== 1) errors.push(`expected exactly one goal node, found ${goals.length}`);
const reach = new Set();
const walk = (id) => { if (reach.has(id)) return; reach.add(id); for (const to of out.get(id) || []) walk(to); };
goals.forEach(walk);
const orphans = [...nodes.keys()].filter((id) => !reach.has(id));
if (orphans.length) errors.push(`not reachable from the goal: ${orphans.join(', ')}`);

const counts = KINDS.map((k) => `${[...kind.values()].filter((v) => v === k).length} ${k}`).join(', ');
console.log(`${nodes.size} nodes (${counts}), ${edges.length} edges (${edges.filter((e) => e.type === 'def').length} definitional, ${edges.filter((e) => e.type === 'just').length} justificational)`);
if (edges.length > 5000) errors.push(`${edges.length} edges is over the widget's maxEdges of 5000`);
for (const e of errors) console.log(`ERROR  ${e}`);
console.log(errors.length ? `${errors.length} problem(s)` : 'OK: a well-founded DAG from the goal down to the primitives');
process.exit(errors.length ? 1 : 0);
```
