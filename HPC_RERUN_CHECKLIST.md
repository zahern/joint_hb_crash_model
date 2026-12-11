# HPC Re-run Checklist — TRB Hard-Braking Paper

Generated 22 Aug 2026 after wiring the verified `hard_braking_events.csv` pipeline
(N=10,780 segments; 2,504,777 raw events; 1,415,932 segment-assigned) into
`trb_template.tex`. Local machine lacks jax/LaTeX; all items below need the HPC.

## 1. Model re-runs (nearmiss_hb_analysis.py)
> **Submitted 26 Aug 2026**: job `25082675.aqua` (`hb_crash_new`, run_hb.pbs) and
> job `25082739.aqua` (`nearmiss_crash_new`, run_nearmiss.pbs) — both QUEUED on
> cpu_batch_exec (4 cpu / 64 GB). `step_02_mcr_search` checkpoint cleared so the
> role search re-runs; all other HB checkpoints resume. Both jobs write into the
> paper folder, so `preprint_main.tex` picks up the refreshed tables/figures on
> the next compile. Post-completion: sync hand-written numbers (tab:mcr,
> tab:decomp_conv, §5.5/§5.11 narration) from the new CSVs, then recompile.
- [~] **SA feature subsets** on current sample — `sa_best_nm.tex`, `sa_best_crash.tex`
      and the §Dual-SA narration numbers (penalised BIC 68,467 / 29,743 are legacy 10,302-gen).
      → **covered by job `25082739`** (queued).
- [x] ~~**Significance-pruned MCR search**~~ — RESOLVED LOCALLY 22 Aug 2026:
      fixed-effect NB refits of both searched variable sets require **zero pruning
      steps** (all coefficients p<0.001; `pruned_specs_results.csv`,
      `pruned_specs.tex`, Table tab:pruned_specs). Degeneracy is attributable to the
      random-correlated block parameterisation. Remaining HPC task: significance-
      constrained ROLE search (which random parts to keep), not variable selection.
      → **unconstrained role search re-running via job `25082675`** (step_02 cleared).
      The significance-constrained variant remains a code change — do NOT edit
      nearmiss_hb_analysis.py while the job is queued (it executes the share copy).
      - HB: drop/fix rdm-ind SDs (IC p=0.103, IV_M p=0.166); degenerate rdm-cor means
        (RSDSO mean ≈ −17.04, p=0.337; PA_COM1 p=0.995; IV_M p=0.997); unlabeled param19–24.
        (param19–24 labelling now fixed at source — see section 2.)
      - Crash: degenerate SL mean ≈ −12.66 (untested); RSDSDG10 mean p=0.997;
        overdispersion insignificant once rdm-cor block included (p=0.121).
- [~] **RP-NB fixed-vs-random comparison table** on current data
      (`rp_nb_comparison.csv` is legacy: ΔBIC −1782 NM / −955 crash, both LR p≈0).
      → **covered by job `25082739`** (nearmiss_crash_analysis.py, ~line 1658).
- [x] ~~**Poisson-vs-NB + functional forms**~~ — DONE locally 22 Aug 2026
      (`local_model_comparison_results.csv`, `local_model_comparison.tex`;
       NB preferred LR=31,400.7; log-AADT wins by 362.7 BIC; raw tier counts add
       nothing directly, p=0.074).
- [~] **Joint-MLE copulas + structure search + conditional-prediction tables**
      (`copula_joint_comparison.csv`, `copula_search_best.csv`,
       Tables tab:copula_joint–tab:copula_pred currently flagged provisional).
      → **covered by job `25082739`** (queued). Note: the conditional-prediction
      support truncation K is now adaptive in nearmiss_hb_analysis.py; if the
      refreshed crash-side tables still look tail-truncated, port the same
      treatment to nearmiss_crash_analysis.py.
- [~] Random-parameters magnitude refresh for Discussion heterogeneity claims.
      → **covered by jobs `25082675` (role search) + `25082739` (RP-NB table)**.

## 2. Script bugs to fix before rerun
- [x] ~~Fragment generator: label correlated-block factor elements (currently `param15–param24`)~~
      FIXED AT SOURCE 26 Aug 2026: `fit_model` labels Cholesky elements
      `chol(<var_i>|<var_j>)` (lower-triangular, row-major) instead of anonymous paramN.
- [x] ~~Populate z/p for rdm-cor component rows (currently `--`)~~ PARTIAL 26 Aug 2026:
      rows are now labelled so `--` entries are interpretable; z/p stay `--` where
      the Hessian yields no usable SE (do not fabricate statistics).
- [x] ~~IRR column sign bug (e.g., crash param17 β=+0.268 but IRR=0.307)~~
      FIXED AT SOURCE 26 Aug 2026: IRR computed only for mean-type parameters
      (intercept/fixed/random-mean); SD/Cholesky/dispersion rows report `--`.
      Root cause: Estimate showed the softplus-transformed SD while IRR used
      exp(raw log-scale param).
- [x] ~~`trb_empirical_bayes.py` CV block: EB(reference-prior) RMSE=0.04 vs observed
      baseline 4.92 — implausible scaling~~ FIXED AT SOURCE 26 Aug 2026:
      reference-prior EB now shrinks with the reference model's OWN moment
      dispersion (`ref_prior_dispersion`), estimated on TRAIN folds only in CV.
      Previously the crash SPF dispersion (α≈18) collapsed w→0, making
      EB(reference) numerically the raw count. Also fixed the `\topruleEstimator`
      glued token and extra brace in the eb_results.tex writer.
- [x] LaTeX emission hardening 26 Aug 2026 (`nearmiss_hb_analysis.py`): `_tex_escape`
      applied to all `_save_tex_table` cells/captions/notes (bare underscores, bare
      `%`, `R^2` outside math mode; `$...$` spans pass through); HB category rows
      display as Candidate / Critical-Likely / Extreme.
- [x] Synthesis verdict 26 Aug 2026: weighs CON evidence (net = PRO − CON). 6/6
      previously printed "STRONG PROXY", contradicting the paper; now prints
      "COMPLEMENTARY SIGNAL". Net + verdict appended to hb_proxy_evidence.csv.
- [x] Conditional-prediction support 26 Aug 2026: `conditional_crash_prediction`
      truncation K now adaptive (per-segment NB CDF ≥ 1−1e-6, hard cap 200)
      instead of the arbitrary flat K=60. NOTE: copula-prediction tables
      (tab:copula_pred) were computed with K=60; re-run on HPC will refresh them.

## 2b. Time-based intervention strategy (NEW 26 Aug 2026)
- `hb_time_intervention.py`: hour×weekday intervention scheduling, gated on HB
  spatial transferability (dLL>0, ≥60% positive folds, coef stability ≥2).
  Current evidence PASSES the gate (dLL=+61.5, 9/11 LGAs, stability 7.17).
- Local run: `python hb_time_intervention.py` (uses temporal_risk_profile.csv).
  HPC run: add `--from-raw hard_braking_events_year.csv` to rebuild the profile
  from the 2.5M timestamped events AND the independent −0.30g scan (fills
  shape_rho; locally unevaluated). Floor rounding reproduces the paper's
  top-decile numbers (16/168 cells → 10.8% capture; weekday/weekend 0.825≈0.83).
- `--rank-by events` gives the volume-targeted variant (26.8% capture in the
  same 16 cells) for enforcement budgeting.
- Outputs: hb_time_intervention_{schedule,regional,summary}.csv, _heatmap.png,
  .tex appendix snippet (hook stubbed, commented, in preprint_main.tex).

## 2c. Random-walk specification validation (NEW 26 Aug 2026)
- `hb_randomwalk_validation.py`: Metropolis walk over inclusion masks
  (symmetric single-variable toggle, Boltzmann target, T=5 BIC), energy =
  significance-penalised BIC under the profile estimator (Poisson IRLS +
  Hauer moment alpha; raw NB2 MLE diverges on these counts). 600 steps from
  the final condensed specs, full sample AND 4,000-row subsample.
- Full-sample: accept 12%/11%, plateaus by step ~300/~150; stable cores
  17 (HB) / 10 (Crash) vars at P>=0.5; 7/11 and 6/8 selected vars at P=1.0;
  fragile selections exposed (SL/PA_COM1/IP in HB; RSDSDG10/MEDSFBar in Crash).
  Subsample: same headline behaviour, core membership shifts (Jaccard
  0.52/0.33) - sample sensitivity documented in the paper.
- Outputs: hb_randomwalk_trace.png, hb_randomwalk_stability.csv,
  hb_randomwalk_summary.csv, hb_randomwalk.tex - all wired into
  preprint_main.tex section 5.5 (fig:randomwalk, tab:randomwalk).

## 2d. Spatial association test (NEW 12 Nov 2026)
- `network_cross_k.py` + `run_network_cross_k.pbs`: marked cross-$K$ test of
  Park, Kim & Kim (2023, TRIP 19:100830) — Heinrich's law as a statement about
  shared *location* factors. Segment midpoints are the mean of a segment's
  snapped hard-braking events; each located segment carries a hard-braking mark
  and a crash mark. Inference is 499 random-labelling permutations of the crash
  marks; no edge correction (the curve is read only against its envelope).
- Verified 12 Nov 2026 on the legacy located sample (`near_miss_ecf.csv`,
  10,302 sub-segments with `centroid_lat/lon`), planar and network mode:
  `python network_cross_k.py --segments near_miss_ecf.csv --n-perm 99
  --out-dir /tmp/nck_pilot` completes and writes all four outputs.
  `--self-test` validates the estimator against synthetic associated /
  independent patterns and must print SELF-TEST PASSED.
- Network mode (the configured default): `--network-gpkg
  SEQ_maps/speed_mapped.gpkg` replaces planar midpoints with OSM shortest
  paths (277,799 nodes / 349,017 edges, 50,786 km; median snap 44 m) and
  normalises by total network length. `--max-snap-m 250` drops the 12.8% of
  segments sitting >250 m from the graph. The reported statistic is the
  relative deviation (K_cross - E_perm)/E_perm, not L(r)-r: the planar
  pi*r^2 baseline does not hold on a linear network.
- Marks are exposure-normalised by default (2026-11-12): both responses are
  divided by daily vehicle-km (AADT x segment length), so the test asks about
  co-located *risk* rather than co-located traffic. `--raw-marks` restores the
  count-based version. On the legacy located sample this flips the conclusion:
  raw counts peak at p(sup)=p(1 km)=0.010 (99 perms, 2m16s, 163,089 m),
  whereas exposure-normalised marks give peak rel +105.4% at 0.25 km,
  p(sup)=0.220 and p(1 km)=0.115 (199 perms, 38.6% at 1 km). I.e. most of the
  raw spatial association is shared traffic volume. Report both if the
  sensitivity is kept in the paper.
- `run_network_cross_k.pbs` runs the exposure-normalised network configuration
  and, since 2026-12-09, the sensitivity sweep as well; add `--raw-marks` for the
  comparison run (to the main test and to both sweep calls).
- Telemetry exposure denominator (2026-11-12): `--exposure-csv seg_exposure.csv`
  (columns: segment id + `n_points`/`gps_points`) replaces AADT x length with
  telemetry pings per segment, which is the right denominator when fleet
  penetration varies by segment. The join tries `segment_id` and the unique
  row `ID` and reports which matched. Verified end-to-end on a synthetic
  per-segment table (10,302/10,302 matched on row id; marks labelled
  "per GPS point" in the log and in the generated table note). **Blocker:
  no real per-segment GPS export exists in the project** - the only telemetry
  exposure on disk is `temporal_risk_profile.csv`, which is dow x hour with no
  spatial dimension. Export per-segment ping counts from the source telemetry
  data to run this for real.
- Snap-tolerance / graph-coverage sweep (2026-11-12):
  `python network_cross_k_sensitivity.py --network-gpkg SEQ_maps/speed_mapped.gpkg --n-perm 99`
  writes `network_cross_k_sensitivity.{csv,tex,png}` (12 runs, ~25 min; the
  distance matrix is built once per graph variant so each tolerance is a
  cheap subset). Verified on the legacy sample: full graph, rel at 1 km
  +23.5% (50 m, p=0.16) to +50.7% (no limit, p=0.07), sup p 0.15-0.30;
  major-roads-only graph, +68.4% to +93.5%, p(1 km)=0.03-0.07 but sup
  p=0.09-0.19. So the deviation is positive at every setting but only the
  sparsest graph and longest snap reach p<0.05 at the single 1-km lag, and no
  configuration is significant globally.
- Sweep restructured (2026-11-12) so the two axes are isolated, emitting two
  tables: `tab:crossk-sens-tol` (tolerance varies, full graph fixed) and
  `tab:crossk-sens-graph` (graph varies, N = 8,979 fixed at the 250 m sample).
  Exposure-normalised marks, 499 permutations. Tolerance axis: rel at 1 km
  rises monotonically +20.6% (50 m) to +50.5% (1000 m), p(1 km) 0.182 to
  0.070, sup 0.378 to 0.158. Graph axis: the sample is the INTERSECTION of the
  250 m snap windows of every graph, N = 8,302 in all three rows (no segment
  more than 250 m from any graph, so no distance is measured from a displaced
  point). Result: +29.0% full, +38.3% motorway--secondary, +36.7%
  motorway--tertiary; p(1 km) 0.146/0.118/0.118, sup 0.236/0.256/0.254; snap
  p50/p95 30/157, 34/189, 33/185 m. Graph coverage still moves the result far
  less than the tolerance axis. **Supersedes** the earlier
  claim that a sparse graph inflates the deviation by ~35 pp: that was an
  artefact of filtering edges without filtering the node set, so points
  snapped to isolated nodes and their distances were dropped as infinite.
  With the node set filtered correctly, graph coverage barely moves the
  result. The sweep is resumable (skips completed rows, caches snap
  distances and per-graph distance matrices) after repeated runner restarts.
- Raw-count sweep RE-RUN under the fixed code (2026-11-13,
  `--raw-marks --n-perm 499`, restructured two-table layout, N = 8,302 joint
  sample). Coverage panel: +25.5% full, +31.4% motorway--secondary, +28.9%
  motorway--tertiary, p(sup) = p(1 km) = 0.002 in all three (the 499-perm
  floor). Tolerance panel: +33.9% (50 m) to +26.0% (no limit), p 0.002
  throughout. Verdict is unchanged from the pre-fix run. The sparse-graph
  magnitudes sit ~+10 pp above the pre-fix run (+18-19%); the mechanism was
  measured rather than assumed on 2026-12-07 -- see the node-filter diagnostic
  below. Every row here, including the no-limit one at n = 10,302, has since
  been recomputed in a single run -- see the single-directory re-run bullet
  below.
- Reproducible from the sweep script alone (2026-12-07): the raw-marks table no
  longer needs a hand-written merge or a manual dedupe. The sweep takes
  `--panels tol,cov|tol|cov` so the two axes can run as separate invocations,
  keys rows by (panel, graph, tolerance), dedupes on load, sorts the tolerance
  block first (ascending, `inf` last) and emits CSV + TeX + figure after EVERY
  row, so an interruption loses nothing and a second invocation resumes
  ("resuming: N configuration(s) already done"). `--graphs` is part of the
  recorded params, so a `--graphs major` run cannot inherit a stale caption.
  `--rebuild --out-dir DIR` regenerates the TeX and figure from the CSV and
  sidecar alone and accepts a legacy flat sidecar.
  Verified 2026-12-07: `--rebuild` on a copy of the pre-rewrite sweep directory
  (9 rows, flat JSON sidecar) reproduces the hand-merged
  `network_cross_k_sensitivity.tex` BYTE-IDENTICALLY (`diff --strip-trailing-cr`,
  exit 0), so the manual merge/reorder/rounding step is provably redundant; and
  a two-invocation run (`--panels cov` then `--panels tol`, 19 permutations,
  3 graphs x 2 tolerances) yields one CSV of 5 unique rows, tolerance block
  first, and one TeX holding both `tab:crossk-sens-tol` and
  `tab:crossk-sens-graph`, whose own `--rebuild` also reproduces the TeX
  exactly. NB `--rebuild` needs the sweep's sidecar (it carries n_perm /
  raw_marks / tolerances); without it the script refuses rather than guess the
  caption. The paper's own exposure-normalised
  `network_cross_k_sensitivity.tex` (the checked-in one, `raw_marks: false`)
  also rebuilds byte-identically from its checked-in CSV + sidecar, so neither
  table now rests on an edit outside the script. Both tables have since been
  recomputed as single-directory runs -- see the two bullets below.
- Single-directory re-run of the raw-marks table (2026-12-08): the table now
  comes from ONE run rather than the 2026-11-13 fragments.
  `--panels tol --raw-marks --n-perm 499` followed by `--panels cov` into the
  same fresh `--out-dir` (same params) produced all 9 rows, including the
  no-limit row at n = 10,302 (~13 min) that had previously been carried over.
  The emitted `network_cross_k_sensitivity.tex` is BYTE-IDENTICAL to the
  hand-merged table (`diff --strip-trailing-cr`, exit 0), and `--rebuild` from
  that directory's CSV alone reproduces it again (exit 0). Every value matches
  the published numbers: tolerance +33.9 / 24.5 / 24.7 / 26.3 / 26.5 / 26.0 %,
  coverage +25.5 / 31.4 / 28.9 %, p(1 km) = 0.002 throughout (no-limit
  p(sup) = 0.004). The CSV differs from the hand-merged one only in block order
  (the script's tolerance-first sort) and in writing the no-limit row at full
  precision instead of 2-3 decimals, which the table rounds identically.
- Single-directory re-run of the exposure-normalised table (2026-12-09): the
  table the paper prints now also comes from ONE run. `--panels tol` followed by
  `--panels cov` (no `--raw-marks`, 499 permutations, both into one fresh
  `--out-dir`) produced all 9 rows, and the emitted
  `network_cross_k_sensitivity.tex` is BYTE-IDENTICAL to the checked-in table
  (`diff --strip-trailing-cr`, exit 0), so the regenerated
  `network_cross_k_sensitivity.{tex,csv,json,png}` REPLACED the repo copies and
  no recompile was needed (the TeX source did not change).
  `--rebuild` from the new CSV + sidecar reproduces the table again (exit 0).
  Every published value is reproduced: tolerance rel at 1 km +20.6 / 26.8 /
  39.1 / 46.4 / 50.5 / 47.0 %, p(1 km) 0.182 / 0.148 / 0.102 / 0.084 / 0.070 /
  0.078, sup p 0.378 down to 0.158; coverage +29.0 / 38.3 / 36.7 %, p(1 km)
  0.146 / 0.118 / 0.118, sup 0.236 / 0.256 / 0.254. The new CSV agrees with the
  previous checked-in one on all nine rows to floating-point noise (worst
  absolute difference 2.1e-10 on `snap_p95_m`, 3.3e-16 on `rel_ref`/`peak_rel`,
  zero elsewhere), so no row changed. The sidecar is now the nested
  `{"params":..., "meta":...}` form (the legacy flat one is still accepted on
  load). The script's own cached distance matrices were reused, because they
  depend on the graph and the segment sample but not on the marks; the marks
  and the 499-permutation tests were recomputed and the shortest-path solves
  were not. Both tables in the paper therefore now rest on one scripted run
  each, not on fragments.
- PBS job regenerates both tables (2026-12-09): `run_network_cross_k.pbs` now
  runs `network_cross_k_sensitivity.py` twice after the main test --
  `--panels tol` then `--panels cov` (exposure-normalised marks, 499
  permutations, `--graphs full,arterial,major`, `--out-dir` the paper folder) --
  so one submission refreshes the main test and both sensitivity tables
  together. Walltime raised from 6 h to 12 h for the 9 extra permutation rows.
  Two details matter for a re-submission: (i) an existing CSV whose sidecar
  already matches the settings makes the sweep skip every row as "done", so
  the job first parks `network_cross_k_sensitivity.{csv,json}` as `*.prev`
  (the TeX and figure are left in place, so the paper still compiles if the
  job dies) and only then recomputes; (ii) the `D_*.npz` / `full_snap.npz`
  distance caches are kept, because they depend on the graph and the segment
  sample and not on the marks -- delete them when `near_miss_ecf.csv` or
  `SEQ_maps/speed_mapped.gpkg` changes, and the job log prints the mtimes of
  both inputs so a stale cache can be spotted. A cold cache is cheap, not
  hours of work: measured on 2026-12-10, the full 10,302 x 10,302 matrix over
  7,595 snapped points took about 10 s to build, so the four caches cost roughly
  1-2 min of compute plus ~1.2 GB of writes. No `.npz` file is in this folder
  (checked 2026-12-10), so the first submission of this job is a cold run.
  Warm timings measured on 2026-12-09 (that run produced the table the paper
  prints): all 9 sweep rows took 25 min -- tolerance panel, 6 rows, ~17 min
  (18:14-18:31); coverage panel, 3 rows, ~8 min (18:31-18:39) -- with both
  distance caches reused. Single-row times depend on machine load: a repeat on
  2026-12-11 with the same caches gave 3.3, 3.3, 4.4 and 11.5 min for the first
  four rows. Size the walltime from the whole run, not from one row. The job
  also fails if any of the seven outputs (main test + both sweep tables) is
  missing, and if one of them is older than a stamp taken just before the main
  test (`$SCRIPT_DIR/.nck_run_stamp`, back-dated one minute, removed after the
  gate), so an old `network_cross_k.tex` left by an earlier run cannot make the
  gate look clean when the main test fails. Since 2026-12-11 it fails on a short
  sweep table too: it counts the data rows of
  `network_cross_k_sensitivity.csv` (header excluded) and errors if there are
  fewer than 9 (6 tolerance + 3 coverage), because the sweep
  skips a row that retains too few segments and still exits 0, so a partly
  skipped sweep would otherwise pass the file gate. It keeps the
  main test's failure while still attempting the sweep. Not yet run on the
  cluster: the PBS edits are checked for syntax only (`bash -n`), and the two
  sweep invocations are the same ones verified locally on 2026-12-09.
  Walltime cap: the script names no queue, so it lands on `cpu_batch_exec`, and
  that queue has accepted and run `walltime=48:00:00` from this folder (job
  25082675, `run_hb.pbs`, `Resource_List: mem=64gb,walltime=48:00:00`, ran
  22:10:20, exit 0; job 24933178 the same). The 12 h request is therefore well
  under the cap and was left at 12 h. The exact `resources_max.walltime` could
  not be read: this machine has no `qstat` and no ssh route to the login node,
  so the check rests on accepted-and-run jobs, not on the queue definition.
- Where the job log goes (2026-12-11): PBS writes the log into the directory
  where `qsub` ran, not into a fixed place. With `#PBS -N network_cross_k` the
  file is `network_cross_k.o<JOBID>`, and `#PBS -j oe` puts the error stream in
  the same file. The job ID is the number `qstat` prints for that job. Submit
  from this folder and the log lands here. A queued job (`qstat -u ahernz`
  shows `Q`) writes no log and no output. The log appears when the job starts
  (`R`). A finished job leaves `qstat -u`, shows in `qstat -x -u ahernz`, and
  its log ends with `Job finished at ... - exit_code=N`. Check this first when
  outputs do not appear: the first submission (2026-12-11) left no log and no
  output in this folder, and no `.npz`, `*.prev` or `.nck_run_stamp` either, so
  that job did not start here. Look up its ID with `qstat -x` before
  re-submitting.
- Environment note (interpreter rebuild, 2026-12-08; still in force 2026-12-09):
  the portable interpreter under /tmp was damaged mid-run --
  every pure-Python file in `site-packages` disappeared at 10:08 on 2026-12-08,
  leaving only binaries and `__pycache__`. The embeddable build ships no `_ssl`,
  so pip cannot bootstrap over HTTPS; the stack was restored by fetching the
  exact published wheels with curl and unpacking them into `site-packages`:
  numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, matplotlib 3.11.2, contourpy 1.4.0,
  cycler 0.12.1, fonttools 4.68.0, kiwisolver 1.5.1, packaging 26.3,
  pillow 13.0.0, pyparsing 3.3.3, python-dateutil 2.9.0.post0, six 1.17.0,
  tzdata 2026.6. `network_cross_k.py --self-test` still prints
  SELF-TEST PASSED and the sweep reproduces the table, so the rebuild is
  faithful; the wheels are kept in /tmp/wheels if it recurs.
- Node-filter diagnostic (2026-12-07): `network_cross_k_nodefilter_check.py`
  isolates the cause of the +18-19% -> +28.9-31.4% shift. It monkeypatches
  `nck.load_network` with a loader that filters edges but keeps every node (the
  pre-fix behaviour), rebuilds the distance matrix with the same
  `nck.network_distance_matrix`, and runs both arms on an identical
  fresh-seeded permutation stream, so only the node set differs. Arms are
  checkpointed (`perm_<key>_<arm>_<n>_<nperm>.npz`, every 25 draws) and
  resumable. Raw marks, 199 permutations, motorway--tertiary graph:
  full250 N = 8,979 -> fixed +26.7% (0 isolated) vs pre-fix +16.8% (1,796 =
  20.0% of units isolated, carrying 32.7% of w1 and 25.9% of w2); joint
  N = 8,302 -> fixed +28.7% (the table's +28.9%) vs pre-fix +18.8% (1,317 =
  15.9% isolated). The node set therefore accounts for ~+9.9 pp and the sample
  change 8,979 -> 8,302 for a further ~+2.0 pp (~+11.7 pp total).
  Cause, corrected: it is NOT attenuation from lost pair mass. obs(r) and
  E_perm[K(r)] share the same normalisation and the same dropped pairs, so a
  common loss of mass cancels in (K-E)/E. The control arm shows it: deleting a
  random 20% of segments (same 1,796-unit count as the isolated set, N = 7,183,
  losing 17.5% of w1 / 19.5% of w2) leaves +25.6%, only 1.1 pp below the fixed
  arm even though it sheds about half the weight the pre-fix arm shed. The
  shift comes from WHICH segments drop:
  the units snapped to isolated nodes are heavier than average (20% of units,
  32.7% of hard braking) and removing them raises the relative deviation, i.e.
  the sparse-graph inflation was a property of the excluded street classes, not
  of shortening the mark vector. Counting those segments in N1/N2 while
  measuring no distance to or from them was the artefact; the corrected value
  is the one to report. Caveat: 199 permutations, one graph, one seed, and the
  control matches the unit count rather than the dropped weight, so treat
  +9.9 pp as an attribution, not an exact partition.
- Raw-count sweep (2026-11-12, `--raw-marks --n-perm 499`, 12 runs):
  rel at 1 km +17.2% to +33.9% against an envelope of about -4% to +8%;
  p at 1 km = 0.002 in all twelve (the 499-permutation floor, so p < 0.002),
  and sup p = 0.002 in 11 of 12 (0.028 for major-roads/no-limit). The raw
  association is therefore insensitive to snap tolerance and graph coverage,
  and the earlier 99-permutation p = 0.010 was floor-limited rather than
  fragile. Provenance: the full-graph variant completed before a runner
  restart, so its six rows were re-read from the job log by a parser (not
  hand-typed); the major-roads rows come from the tool's own CSV. The sweep
  script now rewrites its CSV after every row so a restart cannot lose a run.
- 499-permutation re-run of the major-roads variant (2026-11-12,
  `--graphs major --n-perm 499`, exit 0, 6 tolerances): $p$ at 1 km = 0.074
  (50 m), 0.048 (100 m), 0.038 (250 m), 0.034 (500 m), 0.028 (1000 m), 0.032
  (no limit); sup-test 0.100-0.202 throughout. So the 99-permutation 0.03 was
  not the permutation floor (1/99 = 0.010), but it was coarse: the 1000 m row
  that read 0.06 at 99 perms is 0.028 at 499. The 1-km result survives just
  under 0.05 for every tolerance >= 100 m; the global sup-test never does.
- BLOCKER for the 10,780-segment sample: `hard_braking_events_year.csv` has
  coordinates but NO segment id, and `near_miss_hb_ecf.csv` has no centroids
  (its ids are even written in float/scientific notation, so they will not
  join back to `near_miss_ecf.csv`). Export `segment_id, lon, lat` for the
  10,780 Hom_Sec segments and pass `--segment-points seg_points.csv`; the
  script then never touches the events file.
- Full run: `qsub run_network_cross_k.pbs` (main test on the 10,302 segments,
  8,979 of them inside the 250 m snap, then both sweep panels, 499 perms each).
  Warm, the sweep alone took 25 min for its 9 rows on 2026-12-09, so budget
  30 min or more, and several times that on a loaded machine (2026-12-11: one
  sweep row took 11.5 min). The 12 h walltime covers this. The script echoes
  the detected columns and coverage, so a wrong join is visible in the job log.
- Writes `network_cross_k.{csv,_summary.csv,tex,png}` into the paper folder.
  `preprint_main.tex` already contains the `\IfFileExists{network_cross_k.tex}`
  guard around the location-test material in §5.13, so the paragraph, table
  (tab:crossk) and figure (fig:crossk) appear automatically once the job lands;
  recompile with `latexmk` (bibtex picks up the new Baddeley2021 citation).
- The frequency ratio (71.8:1) and the top-decile hotspot concordance (36.7%
  of crashes in the HB top decile, lift 3.67) in §5.13 are computed directly
  from `near_miss_hb_ecf.csv` by `awk` and need no rerun.

## 3. Build
- [x] ~~`latexmk trb_template.tex`~~ — SUPERSEDED 26 Aug 2026: the paper now builds
      as `preprint_main.tex` (preprint format, 50 pp, clean compile, zero
      undefined references; local MiKTeX). The original TRB-format source was
      archived 22 Nov 2026 to `archive/trb_template.tex` (with its stale
      `archive/trb_template.pdf`); do not build it — it still contains the
      severity-threshold typo (line ~157) and the `Song2026` cite key, and its
      numbers predate the current runs. `trb_template.bib` stays in the root
      because `preprint_main.tex` uses it for its bibliography.
- [ ] After jobs `25082675` / `25082739` finish: verify regenerated tables/figures,
      sync hand-written numbers (tab:mcr, tab:decomp_conv, §5.5/§5.11), recompile
      `preprint_main.tex`.

## Already wired into the paper (no rerun needed)
DE benchmarks (hb_de_best_*.tex, fully significant), encompassing (LR=181.9),
proportionality, transfer (+124.7/+375.8), IFM copula comparison,
latent risk (ρ=0.147), category copulas, LGA transferability, synthesis table,
EB section, refreshed Data section + descriptive stats,
local fixed-effects model comparison (§model-comparison-local: NB-vs-Poisson,
log-AADT functional form, specification hierarchy incl. raw-tier null result),
significance-pruned spec resolution (tab:pruned_specs — zero steps needed),
risk-level screening calibration (§risk-cal / tab:risk_cal: top-decile PAI 6.31,
63.1% capture, slope 1.072),
out-of-sample robustness (§oos / tab:oos: cross-fitted EB ρ=0.887 PAI₁₀ 6.59;
calibrated NB/Poisson magnitude forecasts CITL≈1.01; heavy-tail limits documented),
temporal feasibility note (Conclusions: hour×weekday risk index, threshold-
robust diurnal shape ρ=0.98).
