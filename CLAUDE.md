# Working on this repo

- **Verify with `make check`.** Run it after changing anything in `scripts/`, the
  `Makefile`, `shared/`, `static/css/styles.css` or a book's `myst.yml`. Report its pass/fail summary; don't
  call a change working until it passes.
  - It needs `make dev` and `make serve` stopped, because it starts both itself.
  - It drives a headless browser through every book.
- **Add a check with every new feature.** Add a check to `tests/check.mjs` that fails without the
  feature, then run it once before the fix to see it fail.
