# Findings-first manuscript editing

The original GitHub `preprint_main.tex` is older than the supplied `preprint_main 3.pdf`. The replacement abstract and guarded editing script target the **current accessible main-branch TeX**. The workflow applies the script on push, and commit `41fa6f5` contains the applied edits. The script is idempotent: when the new abstract and headings are already present it reports that state and exits 0; otherwise it refuses to modify an unexpected abstract. Re-run it only on source with the expected original abstract, and do not apply it blindly to a later local manuscript.

## Required additional editorial pass
- Results: remove numerical repetition after Tables 7-10 and 14-18; lead with exposure sensitivity, severity-specific incremental HB and residual dependence, each followed by its table citation.
- Remove all question framing in prose and captions, including the synthesis table and 'The question' introduction paragraph.
- Replace PRO/CON voting with association, structural equivalence, predictive increment and geographic transfer evidence categories.
- Discussion and conclusions: distinguish observed HB from geometry-predicted HB; do not claim broad geographic transfer or a causal intervention benefit from the existing tests.
- Preserve existing labels, equations, citations, and all generated tables. Do not invent results or silently reconcile conflicting copula outputs.
- Add notation and mathematical search formulation to the main methodology in a separate evidence-controlled edit.
- Run `bash check_build.sh` and visually inspect manuscript and supplement PDFs. No build or empirical rerun is claimed by this patch.

## Rationale
The abstract should foreground the finding and its qualification, not duplicate numerical results. The current accessible TeX contains an older copula-null claim and stronger predicted-HB proxy language than the supplied newer PDF. The rewrite therefore uses the supported broad conclusion without copying incompatible old numbers.
