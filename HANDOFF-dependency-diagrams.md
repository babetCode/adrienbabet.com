# Handoff: dependency diagrams from a concept down to its primitives

You are building a **dependency diagram**: a directed acyclic graph (DAG) that starts at one concept (the *goal*) and ends at a fixed set of *primitives*. Every node points to the nodes it depends on. Following the arrows from the goal always ends at the primitives. The diagram is shown on adrienbabet.com in a zoomable, pannable widget.

The finished example is the construction of the real numbers from ¬, ∧, ∃ and ∈:

- Source: `static/data/reals/reals.mmd`
- Page: `sites/math/index.md`
- Widget: `static/widgets/mermaid/`

Copy its conventions. Read `STYLEGUIDE.md` (especially "Big diagrams" and "Data files") and `CLAUDE.md` before you start.

## What you need from the user

1. **The goal**: the concept to build, such as ℝ, "a group", "knowledge" or "a Kalman filter".
2. **The primitives**: the undefined terms everything bottoms out in. If the user gives none, propose a standard set and confirm it first. For mathematics, first-order logic plus ∈ is the usual choice.
3. **Where it goes**: which book and page. A new page needs an entry in that book's `myst.yml` table of contents.

Only build the diagram if the concept is well-founded relative to those primitives: every term must be definable from the primitives in finitely many steps, with no circular definitions (see the `Well-Founded` entry in `shared/glossary.md`). If a definition you need is circular, or needs a term outside the primitives, stop and tell the user. Either extend the primitives (say which) or say the concept isn't well-founded on this base. Don't hide the gap.

## The graph's rules

### Node kinds

Every node gets exactly one `class`:

| class | shape | what it is |
|---|---|---|
| `goal` | `{{"…"}}` hexagon | the concept being built; exactly one |
| `defn` | `["…"]` rectangle | a definition of a term: its label shows the definiens, e.g. `"A ∨ B :⇔ ¬(¬A ∧ ¬B)"` |
| `thm` | `(["…"])` rounded | a theorem, lemma or other proved claim |
| `axiom` | `[/"…"/]` slanted | an unproved premise (axiom, postulate, assumption) |
| `prim` | `(("…"))` circle | a primitive; has no outgoing edges |

Outside mathematics, read "theorem" as any argued claim and "axiom" as any premise accepted without argument. The rules don't change.

### Edge kinds

Edges point from a node to what it depends on, so they run from the goal down to the primitives.

- **Definitional, `-->`**: to every term (a `defn` or `prim`) that appears in the node's statement or definiens. A theorem's definitional dependencies are the terms in its statement.
- **Justificational, `-.->`**: to every `thm` or `axiom` that guarantees the node is legitimate (a definition's existence, uniqueness or well-definedness) or that its proof uses.

A term used only inside a proof, and not in any statement, is not a dependency. Link the lemma or axiom the proof invokes instead.

### Invariants

The validator below checks all of these:

- One goal, and every node is reachable from it.
- No cycles.
- Primitives have no outgoing edges, and every other node has at least one.
- Solid edges go only to `defn` or `prim` nodes; dashed edges only to `thm` or `axiom` nodes.
- No duplicate edges, and every edge's endpoints are defined.

## Traps hit building the reals diagram

- **A justification must not mention what it justifies.** If definition `D` is justified by lemma `L`, and `L`'s statement uses `D`, you get the cycle `D -.-> L --> D`. State the lemma in terms of `D`'s definiens instead. For example, write "for cuts α, β, {p + q : p ∈ α, q ∈ β} is a cut", not "α + β is a cut". The same goes for "this set is the same for every choice of I₀" before defining ℕ.
- **Watch existence chains for loops.** ∅ was first justified by the Axiom of Infinity, but Infinity's statement uses ∅, which made a cycle. The fix was to justify ∅ by Separation plus the first-order logic lemma ∃x (x = x).
- **Treat equality (and similar terms) explicitly.** Either make it a primitive or define it (x = y :⇔ ∀z (z ∈ x ↔ z ∈ y)) and adjust the axioms to match. Don't use it silently.
- **Prefer the fewest axioms and say which you used.** The reals need only Extensionality, Separation, Pairing, Union, Power Set and Infinity; Replacement, Foundation and Choice never come in.
- **Hubs make a tangle.** Everything uses ∀, →, =, ∈. 81 nodes produced 366 edges. That's expected: keep the edges, because the user asked for every direct dependency. Don't drop "implied" edges (transitive reduction) unless the user asks.

## Mermaid conventions

Start the file with `%%` comment lines saying what the diagram is and what the two arrow styles mean. Then use `flowchart TB`, with:

- **Node IDs:** uppercase letters and `_` only, no digits (`THM_LUB`, `AXSEP`). Define every node on its own **indented** line inside a `subgraph`. Both the validator and the test in `tests/check.mjs` count nodes with the pattern `^\s+[A-Z_]+[[({]`.
- **Layers:** one `subgraph ID["Title"] … end` per layer, listed from the goal down to the primitives. For the reals the layers were: ℝ, ℚ, ℤ, ℕ, order and algebra vocabulary, set constructions, axioms, derived logic, primitives.
- **Edges:** group by source with `&`, solid and dashed on separate lines, with a `%%` comment per layer:
  `CUT --> SUB & QSET & EMPTY` and `ADDR -.-> LEM_ADDCUT`.
- **Labels:** always in double quotes. Use Unicode, not LaTeX (ℝ, ∀, ⊆, 𝒫). Write `#lt;` and `#gt;` for < and >. Use `<br/>` for line breaks. Avoid `|`, `;` and `"` inside labels: write set-builder as `{x ∈ A : φ}`.
- **Styling:** end the file with the same `classDef` block as `reals.mmd` (prim, defn, thm, axiom, goal colours), then one `class ID1,ID2,… kind` line per kind.
- **Layout:** leave the layout on Mermaid 12's default (ELK layered). Dagre and ELK-without-subgraphs were worse tangles. `elk.stress` is compact but loses the top-to-bottom flow.

## Steps

1. Agree the goal, primitives and foundation with the user.
2. Draft top-down. Write the goal's definition, list its definitional and justificational dependencies, and repeat for each new node until everything ends at the primitives. Keep a node list as you go; one node per term or claim. Grouping closely related operations into one node is fine, e.g. "+, ·, < on ℤ".
3. Check the mathematics (or argument) itself: every definiens uses only earlier nodes, and every well-definedness or existence obligation has a justification.
4. Write `static/data/<page>/<name>.mmd`.
5. Run the validator (below) until it prints `OK`.
6. Put it on the page:

   ````markdown
   :::{figure}
   :label: fig-<name>

   ```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
   :css: ../../static/widgets/mermaid/mermaid.css
   { "src": "/data/<page>/<name>.mmd", "label": "<one sentence for screen readers>" }
   ```

   <Caption: what is built from what, and the arrow legend: solid = definitional dependencies, dashed = justifications.>
   :::
   ````

   Use `{term}` glossary links in the caption, not in labels. Add any new terms to `shared/glossary.md`.
7. There's no test to wire up. `tests/check.mjs` surveys every page the crawl finds and checks every Mermaid widget it meets against the `.mmd` file that widget loads: every node drawn, nodes wide enough for their lines, readable subgraph titles, zoom, pan, Fit and dark mode. A page that isn't in its book's TOC isn't built, so it isn't checked.
8. Preview with `make dev`. Open the page, press Fit, zoom into a few nodes and check that the labels read correctly in light and dark mode.
9. Run `make check`. It needs `make dev` and `make serve` stopped, and internet access, because the widget loads Mermaid and panzoom from jsDelivr. Report its pass/fail summary.
10. Commit only if the user asks: on `main`, with a short lowercase message such as `group diagram`, no body and no co-author line.

## Validator

Save this to a scratch file (not the repo) and run `node check-dag.mjs static/data/<page>/<name>.mmd`. It parses the conventions above and checks the invariants. On `reals.mmd` it prints:

```
81 nodes (4 prim, 47 defn, 23 thm, 6 axiom, 1 goal), 366 edges (305 definitional, 61 justificational)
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
