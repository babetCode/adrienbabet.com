# Working on this repo

- **Check mystmd.org for MyST questions.** When you're unsure about MyST configuration or syntax
  (`myst.yml`, frontmatter, directives, roles, TOC), consult the docs at https://mystmd.org/guide
  rather than guessing or building a workaround.

- **Verify with `make check`.** Run it after changing anything in `scripts/`, the
  `Makefile`, `shared/`, `static/css/styles.css` or a book's `myst.yml`. Report its pass/fail summary; don't
  call a change working until it passes.
  - It needs `make dev` and `make serve` stopped, because it starts both itself.
  - It drives a headless browser through every book.
- **Add a check with every new feature.** Add a check to `tests/check.mjs` that fails without the
  feature, then run it once before the fix to see it fail.

- never stash, stage, commit, or push anything. If there is a modifying git action that needs to be done then you should tell me to do it manually.
