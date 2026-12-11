"""Sensitivity of the network cross-K test to snap tolerance and graph coverage.

The two axes are separated so each row of the table moves one thing:

  Panel A -- SNAP TOLERANCE, graph fixed (full graph).
      Only the maximum allowed centroid-to-graph distance changes, so the
      segment sample shrinks as the tolerance tightens. This isolates the
      cost of location error against the loss of coverage.

  Panel B -- GRAPH COVERAGE, sample fixed.
      The sample is frozen at the segments within the reference tolerance of
      EVERY graph in the table (the intersection), so no segment's shortest
      path is measured from a displaced location; only the network the
      distances are measured on changes (full -> motorway..secondary ->
      motorway..tertiary).
      N is therefore constant across the block and each row differs in
      network completeness alone.

Reproducibility
---------------
The table is a pure function of (params, meta, rows): every completed row is
appended to the CSV *and* the CSV/TeX/figure are re-emitted immediately, so a
run killed between rows still leaves a valid table for the rows it finished
and a re-run of the same command picks up where it stopped. Two invocations
into the same --out-dir are merged by the script itself (rows are keyed on
(panel, graph, tolerance) and de-duplicated), which is how the two panels can
be computed in separate jobs; ``--rebuild`` regenerates the TeX and figure
from the CSV alone, without touching the network.

Usage
-----
    # both panels in one go
    python network_cross_k_sensitivity.py --network-gpkg SEQ_maps/speed_mapped.gpkg

    # one panel per job, into the same directory (both must pass --graphs)
    python network_cross_k_sensitivity.py --panels tol --graphs full,arterial,major ...
    python network_cross_k_sensitivity.py --panels cov --graphs full,arterial,major ...

    # regenerate TeX/figure from an existing CSV
    python network_cross_k_sensitivity.py --out-dir <dir> --rebuild

Outputs network_cross_k_sensitivity.{csv,tex,png,json} in --out-dir.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

# The embeddable interpreter's ._pth file pins sys.path, so the script
# directory has to be added explicitly for the sibling module import.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import network_cross_k as nck  # noqa: E402

ARTERIAL = ["motorway", "trunk", "primary", "secondary"] + \
           [c + "_link" for c in ("motorway", "trunk", "primary", "secondary")]
MAJOR = ARTERIAL + ["tertiary", "tertiary_link"]

GRAPHS = {"full": ("full graph", None),
          "arterial": ("motorway--secondary", ARTERIAL),
          "major": ("motorway--tertiary", MAJOR)}
GRAPH_ORDER = {label: i for i, (label, _) in enumerate(GRAPHS.values())}
PANEL_NAMES = {"tol": "tolerance", "cov": "coverage"}

CSV_NAME = "network_cross_k_sensitivity.csv"
TEX_NAME = "network_cross_k_sensitivity.tex"
PNG_NAME = "network_cross_k_sensitivity.png"
JSON_NAME = "network_cross_k_sensitivity.json"


def parse_tolerances(text):
    out = []
    for tok in text.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        out.append(np.inf if tok in ("inf", "none", "all") else float(tok))
    return out


def fmt_tol(t):
    return "none" if (t is None or pd.isna(t) or np.isinf(float(t))) else f"{float(t):g}"


def row_key(panel, graph, tol_m):
    """Canonical identity of a row; de-duplication and resume both key on it."""
    return (str(panel), str(graph), fmt_tol(tol_m) if panel == "tolerance" else "")


def sort_rows(rows):
    """Tolerance block first (ascending tolerance), then the coverage block."""
    def key(r):
        if r["panel"] == "tolerance":
            t = r.get("tol_m")
            t = np.inf if (t is None or pd.isna(t)) else float(t)
            return (0, t, 0.0)
        return (1, 0.0, float(GRAPH_ORDER.get(r["graph"], 99)))
    return sorted(rows, key=key)


def dedupe(rows):
    """Last row wins, so a recomputed configuration replaces a stale one."""
    out = {}
    for r in rows:
        out[row_key(r["panel"], r["graph"], r.get("tol_m"))] = r
    return sort_rows(list(out.values()))


def load_rows(path):
    if not os.path.isfile(path):
        return []
    df = pd.read_csv(path)
    rows = df.to_dict("records")
    for r in rows:
        r["panel"] = str(r["panel"])
        r["graph"] = str(r["graph"])
        t = r.get("tol_m")
        r["tol_m"] = (np.nan if (t is None or pd.isna(t)) else float(t))
    return dedupe(rows)


def load_sidecar(path):
    """Return (params, meta); tolerates the legacy flat sidecar (params only)."""
    if not os.path.isfile(path):
        return None, None
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    if "params" in blob:
        return blob["params"], blob.get("meta")
    return blob, None


def table_meta(rows, params, stored=None):
    """Metadata for the captions; derived from the rows wherever possible so
    that --rebuild regenerates byte-identical TeX from the CSV alone."""
    meta = dict(stored or {})
    meta.update(n_perm=params["n_perm"], ref_km=params["ref_km"],
                ref_tol_m=params["ref_tol_m"])
    meta.setdefault("mark_label", "raw counts" if params.get("raw_marks")
                    else "events and crashes per vehicle-km")
    tol_rows = [r for r in rows if r["panel"] == "tolerance"]
    cov_rows = [r for r in rows if r["panel"] == "coverage"]
    if tol_rows:
        # the widest tolerance row is the one closest to the full sample, which
        # is the population its snap statistics describe
        widest = max(tol_rows, key=lambda r: r["n"])
        meta.setdefault("full_net_km", float(widest["net_km"]))
        meta.setdefault("full_snap_median", float(widest["snap_median_m"]))
    if cov_rows:
        meta["ref_n"] = int(cov_rows[0]["n"])
    meta.setdefault("ref_n", 0)
    meta.setdefault("full_net_km", float("nan"))
    meta.setdefault("full_snap_median", float("nan"))
    return meta


def write_tex(path, rows, meta):
    tol_rows = [r for r in rows if r["panel"] == "tolerance"]
    cov_rows = [r for r in rows if r["panel"] == "coverage"]
    ref = f"{meta['ref_km']:g}"
    lines = ["% Auto-generated by network_cross_k_sensitivity.py"]
    if tol_rows:
        lines += [
            r"\begin{table}[!ht]",
            r"  \centering",
            rf"  \caption{{Snap-tolerance sensitivity, with the road graph held fixed."
            rf" Marks are {meta['mark_label']}; only the maximum centroid-to-graph"
            rf" distance changes, so $N$ falls as the tolerance tightens."
            rf" Permutations: ${meta['n_perm']}$.}}",
            r"  \label{tab:crossk-sens-tol}\small",
            r"  \begin{tabular}{rrrrrr}",
            r"    \toprule",
            rf"    Snap tol.\ (m) & $N$ (\%) & $p$ (sup) & $p$ at {ref} km"
            rf" & Rel.\ at {ref} km (\%) & Peak rel.\ (\%) \\",
            r"    \midrule",
        ]
        for r in tol_rows:
            lines.append(
                rf"    {fmt_tol(r['tol_m'])} & {int(r['n'])} ({r['pct']:.0f})"
                rf" & {r['p_sup']:.3f} & {r['p_ref']:.3f}"
                rf" & {100 * r['rel_ref']:+.1f} & {100 * r['peak_rel']:+.1f} \\")
        lines += [
            r"    \bottomrule",
            r"  \end{tabular}",
            "",
            rf"  \emph{{Note:}} every row uses the same graph, so differences are"
            rf" attributable to location error alone; the full-graph network is"
            rf" {meta['full_net_km']:.0f} km with a median snap error of"
            rf" {meta['full_snap_median']:.0f} m.",
            r"\end{table}",
            "",
        ]
    if cov_rows:
        lines += [
            r"\begin{table}[!ht]",
            r"  \centering",
            rf"  \caption{{Graph-coverage sensitivity at a fixed segment sample."
            rf" The $N={meta['ref_n']}$ segments lying within"
            rf" {fmt_tol(meta['ref_tol_m'])} m of \emph{{every}} graph are held"
            rf" constant and only the network used for the distances changes, so"
            rf" each row differs in network completeness alone and no distance is"
            rf" measured from a segment placed far from its true location.}}",
            r"  \label{tab:crossk-sens-graph}\small",
            r"  \begin{tabular}{lrrrrr}",
            r"    \toprule",
            rf"    Graph & Length (km) & Snap err.\ p50 / p95 (m) & $p$ (sup)"
            rf" & $p$ at {ref} km & Rel.\ at {ref} km (\%) \\",
            r"    \midrule",
        ]
        for r in cov_rows:
            lines.append(
                rf"    {r['graph']} & {r['net_km']:.0f}"
                rf" & {r['snap_median_m']:.0f} / {r['snap_p95_m']:.0f}"
                rf" & {r['p_sup']:.3f} & {r['p_ref']:.3f}"
                rf" & {100 * r['rel_ref']:+.1f} \\")
        lines += [
            r"    \bottomrule",
            r"  \end{tabular}",
            "",
            rf"  \emph{{Note:}} the sample is the intersection of the"
            rf" {fmt_tol(meta['ref_tol_m'])} m snap windows of all graphs listed, so"
            rf" $N$ is identical in every row and differences are attributable to"
            rf" network completeness and to the longer detours a sparser graph"
            rf" forces, not to a changing sample or to displaced segment locations.",
            r"\end{table}",
            "",
        ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def write_figure(path, rows, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = meta["ref_km"]
    tol_rows = [r for r in rows if r["panel"] == "tolerance"
                and not np.isinf(float(r["tol_m"]))]
    cov_rows = [r for r in rows if r["panel"] == "coverage"]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))

    x = [r["tol_m"] for r in tol_rows]
    axes[0].plot(x, [100 * r["rel_ref"] for r in tol_rows], "o-", color="C0")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("snap tolerance (m)")
    axes[0].set_ylabel(
        r"$(K_{\mathrm{cross}}(r)-E_{\mathrm{perm}})/E_{\mathrm{perm}}$"
        " at " + f"{ref:g}" + " km (%)")
    axes[0].set_title("snap tolerance (graph fixed)", fontsize=9)
    axes[0].axhline(0.0, color="0.4", lw=0.8, ls=":")

    y = [100 * r["rel_ref"] for r in cov_rows]
    axes[1].bar([r["graph"] for r in cov_rows], y, color="C1", width=0.6)
    axes[1].set_ylabel("")
    axes[1].set_title(f"graph coverage (N = {meta['ref_n']:,} fixed)",
                      fontsize=9)
    axes[1].axhline(0.0, color="0.4", lw=0.8, ls=":")
    axes[1].tick_params(axis="x", labelsize=8)

    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)


def emit(out_dir, rows, meta):
    """Write the CSV, TeX and figure from the rows currently in hand."""
    rows = dedupe(rows)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, CSV_NAME), index=False)
    write_tex(os.path.join(out_dir, TEX_NAME), rows, meta)
    write_figure(os.path.join(out_dir, PNG_NAME), rows, meta)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="near_miss_ecf.csv")
    ap.add_argument("--network-gpkg", default=None,
                    help="required unless --rebuild")
    ap.add_argument("--n-perm", type=int, default=499)
    ap.add_argument("--rmax-km", type=float, default=5.0)
    ap.add_argument("--step-km", type=float, default=0.25)
    ap.add_argument("--ref-km", type=float, default=1.0)
    ap.add_argument("--tolerances", default="50,100,250,500,1000,inf")
    ap.add_argument("--ref-tol-m", type=float, default=250.0,
                    help="tolerance defining the fixed sample for the "
                         "graph-coverage panel")
    ap.add_argument("--graphs", default="full,arterial,major",
                    help="graphs for the coverage panel: any of "
                         "full,arterial,major. Also fixes the membership of the "
                         "joint coverage sample, so repeated invocations into "
                         "one --out-dir must pass the same list.")
    ap.add_argument("--panels", default="tol,cov",
                    help="which panels to compute: any of tol,cov")
    ap.add_argument("--rebuild", action="store_true",
                    help="regenerate CSV/TeX/figure from the existing rows "
                         "without recomputing anything")
    ap.add_argument("--raw-marks", action="store_true")
    ap.add_argument("--exposure-csv", default=None,
                    help="per-segment telemetry exposure table "
                         "(segment id + n_points/gps_points)")
    ap.add_argument("--exposure-col", default=None,
                    help="explicit exposure column name in --exposure-csv")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    wanted = {g.strip().lower() for g in args.graphs.split(",") if g.strip()}
    unknown = wanted - set(GRAPHS)
    if unknown:
        raise SystemExit(f"ERROR: unknown --graphs value(s): {sorted(unknown)}")
    panels = {PANEL_NAMES[p.strip().lower()] for p in args.panels.split(",")
              if p.strip()}
    if not panels:
        raise SystemExit("ERROR: --panels selects nothing (use tol,cov)")

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, CSV_NAME)
    meta_path = os.path.join(args.out_dir, JSON_NAME)

    if args.rebuild:
        rows = load_rows(csv_path)
        if not rows:
            raise SystemExit(f"ERROR: no rows to rebuild in {csv_path}")
        params, stored = load_sidecar(meta_path)
        if params is None:
            raise SystemExit(
                f"ERROR: {meta_path} is missing, so the caption cannot state "
                f"the permutation count. Rebuild from the directory that holds "
                f"the sweep's own sidecar.")
        print(f"  rebuilding {len(rows)} row(s) from {csv_path}", flush=True)
        rows = emit(args.out_dir, rows, table_meta(rows, params, stored))
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"\nRebuilt table/figure in {args.out_dir} from the CSV alone")
        return

    if not args.network_gpkg:
        raise SystemExit("ERROR: --network-gpkg is required unless --rebuild")

    tols = parse_tolerances(args.tolerances)
    params = dict(n_perm=args.n_perm, raw_marks=bool(args.raw_marks),
                  ref_tol_m=args.ref_tol_m, ref_km=args.ref_km,
                  tolerances=[float(t) for t in tols],
                  graphs=sorted(wanted))

    rows = []
    stored = None
    if os.path.isfile(csv_path):
        prev, stored = load_sidecar(meta_path)
        if prev is not None and prev != params:
            raise SystemExit(
                f"ERROR: {csv_path} was produced with different settings "
                f"({prev}); use a clean --out-dir rather than mixing runs.")
        rows = dedupe(load_rows(csv_path))
        print(f"  resuming: {len(rows)} configuration(s) already done",
              flush=True)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(dict(params=params, meta=stored or {}), fh)

    seg = nck.load_segments(args.segments, exposure_csv=args.exposure_csv,
                            exposure_col=args.exposure_col)
    df = seg.dropna(subset=["lat", "lon"]).copy()

    expo = None
    if not args.raw_marks and "exposure" in df.columns:
        expo = df["exposure"].to_numpy(float)
        good = np.isfinite(expo) & (expo > 0)
        df = df[good].reset_index(drop=True)
        expo = expo[good]
    if expo is None:
        mark_label = "raw counts"
    elif "exposure_kind" in df.columns and (df["exposure_kind"] == "gps").any():
        mark_label = "events and crashes per GPS point"
    else:
        mark_label = "events and crashes per vehicle-km"

    hb = df["hb_total"].to_numpy(float)
    crash = df["crashes"].to_numpy(float)
    w1 = hb if expo is None else hb / expo
    w2 = crash if expo is None else crash / expo
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    n_all = len(df)
    edges = np.arange(0.0, args.rmax_km * 1000.0 + 1.0,
                      args.step_km * 1000.0)

    def done(panel, graph, tol_m):
        key = row_key(panel, graph, tol_m)
        return any(row_key(r["panel"], r["graph"], r.get("tol_m")) == key
                   for r in rows)

    def run(label, idx, D, area, snap_median, panel, graph, tol_m, net_km,
            snap_p95=np.nan):
        n = len(idx)
        if n < 200:
            print(f"  [skip] {label}: only {n} segments")
            return
        if D is None:
            sub = None
        elif D.shape == (n, n):
            sub = D                      # already restricted to this sample
        else:
            sub = D[np.ix_(idx, idx)]
        x, y = nck.to_metres(lat[idx], lon[idx])
        c = nck.run_contrast(label, x, y, w1[idx], w2[idx], area, edges,
                             args.n_perm, np.random.default_rng(args.seed),
                             ref_km=args.ref_km, D=sub)
        rows.append(dict(panel=panel, graph=graph, tol_m=float(tol_m), n=n,
                         pct=100.0 * n / n_all, net_km=net_km,
                         snap_median_m=float(snap_median),
                         snap_p95_m=float(snap_p95),
                         p_sup=c["p_global"],
                         p_ref=float(c["p_point"][c["iref"]]),
                         rel_ref=float(c["rel"][c["iref"]]),
                         peak_rel=float(c["rel"][c["peak"]]),
                         peak_r_km=float(c["r"][c["peak"]] / 1000.0)))
        # emit after every row: a killed run still leaves a valid table, and a
        # re-run resumes from it instead of restarting the panel
        emit(args.out_dir, rows, table_meta(rows, params, dict(
            stored or {}, mark_label=mark_label)))

    # ---- full-graph snap (and distances when the tolerance panel runs) ----
    snap_cache = os.path.join(args.out_dir, "full_snap.npz")
    dcache_full = os.path.join(args.out_dir, f"D_full_all_{n_all}.npz")
    need_tol = bool(tols) and "tolerance" in panels and \
        not all(done("tolerance", "full graph", t) for t in tols)
    D = None
    if not need_tol and os.path.isfile(snap_cache):
        z = np.load(snap_cache)
        snap_full, area = z["snap"], float(z["net_km"]) * 1000.0
        print("  reusing cached snap distances", flush=True)
    elif os.path.isfile(dcache_full):
        z = np.load(dcache_full)
        D, area, snap_full = z["D"], float(z["net_km"]) * 1000.0, z["snap"]
        np.savez(snap_cache, snap=snap_full, net_km=area / 1000.0)
        print("  reusing cached full-graph distances", flush=True)
    elif need_tol:
        D, area, stats, _ = nck.network_distance_matrix(
            args.network_gpkg, lat, lon, args.rmax_km * 1000.0,
            max_snap_m=None)
        snap_full = stats["dist"]
        np.savez(dcache_full, D=D, snap=snap_full, net_km=area / 1000.0)
        np.savez(snap_cache, snap=snap_full, net_km=area / 1000.0)
    else:
        _, area, stats, _ = nck.network_distance_matrix(
            args.network_gpkg, lat, lon, args.rmax_km * 1000.0,
            max_snap_m=None, snap_only=True)
        snap_full = stats["dist"]
        np.savez(snap_cache, snap=snap_full, net_km=area / 1000.0)
    print(f"  full graph {area/1000:,.0f} km | median snap "
          f"{np.median(snap_full):,.0f} m", flush=True)
    full_net_km = area / 1000.0
    full_snap_med = float(np.median(snap_full))

    extra = dict(mark_label=mark_label, full_net_km=full_net_km,
                 full_snap_median=full_snap_med)

    # ---- Panel A: snap tolerance on the full graph -----------------------
    if "tolerance" in panels:
        print("=== panel A: snap tolerance (full graph fixed) ===", flush=True)
        for t in tols:
            m = snap_full <= t
            if not m.any():
                print(f"  [skip] tolerance {fmt_tol(t)} m retains nothing")
                continue
            if done("tolerance", "full graph", t):
                print(f"  [done] tol {fmt_tol(t)} m: already in the CSV",
                      flush=True)
                continue
            run(f"tol {fmt_tol(t)} m", np.flatnonzero(m), D, area,
                float(np.median(snap_full[m])), "tolerance", "full graph", t,
                full_net_km, float(np.percentile(snap_full[m], 95)))
        del D
        D = None

    # ---- Panel B: graph coverage on a fixed, jointly-located sample ------
    # The sample is the intersection of the reference tolerance over EVERY
    # graph in the table, so no segment's shortest path is measured from a
    # misplaced point (a segment 15 km off a sparse graph would otherwise
    # contribute a distance between two wrong locations).
    if "coverage" in panels:
        snap_by_graph = {"full": snap_full}
        for key in ("arterial", "major"):
            if key not in wanted:
                continue
            _, _, st_k, _ = nck.network_distance_matrix(
                args.network_gpkg, lat, lon, args.rmax_km * 1000.0,
                highway_classes=GRAPHS[key][1], snap_only=True)
            snap_by_graph[key] = st_k["dist"]
            print(f"  [{GRAPHS[key][0]}] snap p50 {st_k['median']:,.0f} m | "
                  f"p95 {st_k['p95']:,.0f} m", flush=True)

        ref_mask = snap_full <= args.ref_tol_m
        for key, d in snap_by_graph.items():
            ref_mask &= d <= args.ref_tol_m
        n_ref = int(ref_mask.sum())
        print(f"=== panel B: graph coverage (N = {n_ref:,} within "
              f"{args.ref_tol_m:g} m of every graph) ===", flush=True)
        lat_s, lon_s = lat[ref_mask], lon[ref_mask]
        for key in ("full", "arterial", "major"):
            if key not in wanted:
                continue
            label, classes = GRAPHS[key]
            if done("coverage", label, np.nan):
                print(f"  [done] graph {label}: already in the CSV",
                      flush=True)
                continue
            # distances are cached separately: a restart then only has to redo
            # the permutation test, not the shortest-path solve
            dcache = os.path.join(args.out_dir, f"D_{key}_{n_ref}.npz")
            if os.path.isfile(dcache):
                z = np.load(dcache)
                Dg = z["D"]
                area_g = float(z["net_km"]) * 1000.0
                smed, sp95 = float(z["median"]), float(z["p95"])
                print(f"  [{label}] reusing cached distances", flush=True)
            else:
                Dg, area_g, st_g, _ = nck.network_distance_matrix(
                    args.network_gpkg, lat_s, lon_s, args.rmax_km * 1000.0,
                    max_snap_m=None, highway_classes=classes)
                smed, sp95 = st_g["median"], st_g["p95"]
                np.savez(dcache, D=Dg, net_km=area_g / 1000.0, median=smed,
                         p95=sp95)
            print(f"  [{label}] {area_g/1000:,.0f} km | median snap "
                  f"{smed:,.0f} m | p95 {sp95:,.0f} m", flush=True)
            # index the ORIGINAL arrays by the sample positions, so the marks
            # refer to the same segments whose distances are in Dg
            run(f"graph {label}", np.flatnonzero(ref_mask), Dg, area_g,
                smed, "coverage", label, np.nan, area_g / 1000.0, sp95)
            del Dg

    out = emit(args.out_dir, rows, table_meta(
        rows, params, dict(stored or {}, **extra)))
    print("\n" + pd.DataFrame(out).to_string(index=False))
    print(f"\nWrote sensitivity table/figure to {args.out_dir}")


if __name__ == "__main__":
    main()
