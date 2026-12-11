# Balance data

Precomputed results for `sites/math/balance.md`, served at `/data/balance/`.

**Source.** The [Human Balance Evaluation Database](https://physionet.org/content/hbedb/1.0.0/) v1.0.0 (Santos & Duarte, 2016, doi:10.7717/peerj.2648), from PhysioNet, under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/hbedb/view-license/1.0.0/). These files are derived from it.

**How they are made.** `make balance-data` runs `scripts/balance_data.mjs`. It downloads the dataset into `.cache/hbedb/` (gitignored) and measures all 1,930 trials. It uses the same code as the page's widgets (`static/widgets/balance/balance.mjs`), then rewrites this folder (except this README). Don't edit the files by hand.

| File | Contents |
|---|---|
| `cohort-0.json`, `cohort-5.json`, `cohort-10.json` | Every trial's measures, with 0, 5 or 10 s discarded at the start, plus each person's age, sex and age group. Values are rounded to 4 significant figures. |
| `people/<id>.json` | One person's 12 COP traces (25 Hz, 20 µm steps, delta-coded), and their mean diffusion and spectrum curves per condition for each trim. Curve values are rounded to 3 significant figures. |
