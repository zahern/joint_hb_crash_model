# Findings-first manuscript editing

`preprint_main.tex` in this branch now matches the latest local manuscript source (825 lines, synced 2026-12-29). The local `main` is two commits ahead of GitHub `main` `49203f5` and has uncommitted manuscript work; the newest source already contains the findings-first abstract, four declarative headings and corrected claims. The PR diff against GitHub `main` therefore carries both the newer local manuscript text and the findings-first edits.

The guarded editing script targets both the older GitHub source and the latest local source. It is idempotent: when the new abstract and headings are already present it reports that state and exits 0; otherwise it accepts either the older or the current original abstract opening, refuses unexpected source, preserves line endings, and writes the original to `preprint_main.before_findings_first.tex.bak`. Re-run it only on source with one of those expected abstract openings, and review the diff before committing.

## Required additional editorial pass
- Results: remove numerical repetition after Tables 7-10 and 14-18; lead with exposure sensitivity, severity-specific incremental HB and residual dependence, each followed by its table citation.
- Remove all question framing in prose and captions, including the synthesis table and 'The question' introduction paragraph.
- Replace PRO/CON voting with association, structural equivalence, predictive increment and geographic transfer evidence categories.
- Discussion and conclusions: distinguish observed HB from geometry-predicted HB; do not claim broad geographic transfer or a causal intervention benefit from the existing tests.
- Preserve existing labels, equations, citations, and all generated tables. Do not invent results or silently reconcile conflicting copula outputs.
- Add notation and mathematical search formulation to the main methodology in a separate evidence-controlled edit.
- Run `bash check_build.sh` and visually inspect manuscript and supplement PDFs. No build or empirical rerun is claimed by this patch.

## Rationale
The abstract should foreground the finding and its qualification, not duplicate numerical results. The earlier GitHub TeX contained an older copula-null claim and stronger predicted-HB proxy language; the latest local source already revises several of those claims. The rewrite uses the supported broad conclusion without copying incompatible old numbers.
