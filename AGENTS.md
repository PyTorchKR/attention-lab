# Attention Lab

## Languages

- Maintain Korean and English together. Translate navigation, controls, accessible names, the guide, diagrams, calculation steps, paper findings, search and CSV exports. Keep example sentences bilingual where they illustrate translation.
- In automatic mode, follow the first supported primary language in `navigator.languages`, falling back to `navigator.language` if the list is unavailable or empty. Support `ko` and `en` including regional variants. Use English when neither matches.
- Persist only explicit language choices. Returning to automatic mode clears the override. Keep the current route, selection and calculation step when switching languages.
- Share method IDs, references, numerical inputs and calculations across languages. Keep English catalog entries in `site/english.js` aligned with `site/catalog.js` and `site/notes.js`. Preserve the scope, units and baselines of reported results.
- Run `node --test` and check both languages in a browser, including mobile layout, SVG labels, manual selection and automatic detection.

## Sitemap

- When adding, removing or renaming attention methods, lessons, public views or PDFs, run `node scripts/sitemap.mjs` and include the updated `site/sitemap.xml`. Methods and lessons come from the catalog and lesson data. Update the generator for other public views or downloads.
- Use the root URL for the gallery and `?view=<id>` for individual methods. Keep sitemap URLs free of fragments and verify that new URLs open the intended view directly. Run `node --test` to check for stale entries.
- Include Korean (`lang=ko`), English (`lang=en`) and default (no language parameter) URLs for each view with reciprocal hreflang links. Link the two PDF translations to each other. A linked language takes precedence over saved preferences without changing storage.

## Offline study guides

- When adding, removing or reordering methods, or changing explanations, translations, equations, findings, references, diagrams or example calculations, regenerate **both** `site/attention-lab-ko.pdf` and `site/attention-lab-en.pdf` and include them with the change. Edit shared site data first. Keep the guide introduction and print layout in `scripts/guide.mjs` and `scripts/guide.css`.
- From the project root with Node 24+, Google Chrome and Korean fonts installed, run:

  ```sh
  guide_deps=$(mktemp -d /tmp/attention-guide.XXXXXX)
  npm install --prefix "$guide_deps" --no-audit --no-fund playwright-core@1.66.1
  NODE_PATH="$guide_deps/node_modules" node scripts/guide.mjs
  node --test
  ```

- The generator uses catalog order and checks layout before printing. Fix overflowing pages before shipping. Verify one introduction, one contents page per 40 methods (round up), then one page per method in each PDF. Check changed pages visually for Korean glyphs, math, diagram labels and clipping. Check contents links and both downloads in the Guide dialog. Keep the README links current.
