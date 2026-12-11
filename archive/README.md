# Archive: superseded TRB-format source

`trb_template.tex` was the main document of this project until 26 Aug 2026, when the
paper moved to the preprint format in `preprint_main.tex` (see `HPC_RERUN_CHECKLIST.md`
§3). It was archived on 22 Nov 2026 together with the build it produced
(`trb_template.pdf`, built 14 Jul 2026, plus its `.aux/.bbl/.blg/.log/.out/.synctex.gz`).

Do not build or cite these files:

- The numbers predate the current runs and no longer match the paper (e.g. the
  encompassing test is LR = 181.9 and ΔBIC = −172.6 here, versus LR = 148.9 and
  ΔBIC ≈ −140 in `preprint_main.tex`).
- It still carries the known severity-threshold typo (line ~157) and the `Song2026`
  cite key, left untouched as recorded in the checklist.
- Wording is frozen at archive time; later corrections to the paper (e.g. the
  "LGAs" naming for the 9-of-11 hard-braking-proxy result) are not back-ported here.

`trb_template.bib` remains in the project root because `preprint_main.tex` uses it
via `\bibliography{trb_template}`.
