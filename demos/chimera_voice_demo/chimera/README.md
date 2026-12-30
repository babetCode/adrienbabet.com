# Where these files come from

`LICENSES.txt` has the notices that must be published with them.

## chimera.wasm

The voice: [Chimera](https://github.com/jamesondh/chimera-vocal-synth), a simulation of the vocal
tract, at commit `f277ac47d98cca339132dc56a615e78a8b7dd9c8`. Its repo has only the source. This
file was built from it, unchanged, with Rust 1.101.0:

```sh
rustup target add wasm32-unknown-unknown
CARGO_PROFILE_RELEASE_STRIP=symbols cargo build -p chimera-wasm --release --locked --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/chimera_wasm.wasm <this folder>/chimera.wasm
```

`../engine.mjs` calls it. A newer Chimera may take its input in another layout. Then
`engine.mjs` refuses to run it, and has to be updated to match `crates/chimera-wasm/src/lib.rs`.

## dictionary.txt.gz

How 126,052 words are said: [CMUdict](https://github.com/cmusphinx/cmudict), as Chimera packs it in
`public/data/cmudict.txt.gz`. Each line has a word, a tab, and its sounds in CMUdict's own
symbols, such as `sip	S IH1 P`. The lines are in a new order:

1. Words that the demo may suggest when the reader changes a sound: those in sizes 10 to 50 of the
   [SCOWL](http://wordlist.aspell.net) word lists, American and general, from common to rare.
2. An empty line.
3. All other words. The demo can read them, but doesn't suggest them: names, rare words,
   possessives, and vulgar words and slurs (those in SCOWL's own lists and in
   [LDNOOBW](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words),
   and some more).
