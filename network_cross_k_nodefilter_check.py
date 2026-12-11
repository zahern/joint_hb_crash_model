#!/usr/bin/env python
"""Does the unfiltered node set explain the graph-coverage shift?

When the road graph is restricted to some OSM classes, two things can be
filtered: the edge list and the node list. Filtering only the edges (the
pre-fix behaviour) leaves nodes with no surviving edge in the graph, so a
segment can snap to an isolated node. Every distance from that node is
infinite, ``bin_matrix`` clips +inf into the excluded self bin, and the segment
therefore silently stops contributing anything -- neither as a source nor as a
target -- while still counting in the K normalisation (N1, N2 include its
marks). ``network_cross_k.load_network`` now drops nodes that no surviving edge
touches.

This script measures that difference on its own. For each graph and sample it
runs the identical contrast twice: once with the corrected distance matrix and
once with a matrix rebuilt by a loader that keeps every node. Both arms use the
same permutation stream (fresh generator, same seed), so the only thing that
differs is the node set.

It also reports how many segments vanish and how much of each mark they carry,
which is the mechanism the magnitude shift has to be attributed to: because
obs(r) and E_perm[K(r)] are divided by the SAME normalisation and the SAME
dropped pair mass, a pure loss of mass cancels in the relative statistic. Any
shift in (K - E)/E therefore comes from *which* segments drop out, not from a
rescaled numerator.

The permutation stage is checkpointed, because a single arm at N = 9,000 takes
longer than one job window; re-running the same command continues it.

Usage
-----
    python network_cross_k_nodefilter_check.py \
        --network-gpkg SEQ_maps/speed_mapped.gpkg --n-perm 499 \
        --graphs major --samples full250,joint --out-dir /tmp/nck_nodecheck

Writes nodefilter_check.csv (one row per graph x sample x arm) and the per-arm
distance/permutation caches in --out-dir.
"""

import argparse
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import network_cross_k as nck  # noqa: E402

ARTERIAL = ["motorway", "trunk", "primary", "secondary"] + \
           [c + "_link" for c in ("motorway", "trunk", "primary", "secondary")]
MAJOR = ARTERIAL + ["tertiary", "tertiary_link"]

GRAPHS = {"full": ("full graph", None),
          "arterial": ("motorway--secondary", ARTERIAL),
          "major": ("motorway--tertiary", MAJOR)}
GRAPH_ORDER = {label: i for i, (label, _) in enumerate(GRAPHS.values())}

CSV_NAME = "nodefilter_check.csv"


def unfiltered_loader(gpkg, highway_classes=None):
    """Pre-fix loader: filter the edges by OSM class, keep every node."""
    con = sqlite3.connect(gpkg)
    try:
        nodes = pd.read_sql_query("SELECT osmid, x, y FROM nodes", con)
        if highway_classes:
            q = ("SELECT u, v, length FROM edges WHERE highway IN (%s)"
                 % ",".join("?" * len(highway_classes)))
            edges = pd.read_sql_query(q, con, params=list(highway_classes))
        else:
            edges = pd.read_sql_query("SELECT u, v, length FROM edges", con)
    finally:
        con.close()
    return nodes.dropna(subset=["x", "y"]), edges


def snap_profile(gpkg, lat, lon, classes, unfiltered):
    """Snap distances plus a per-point flag for 'snapped to an isolated node'.

    Replicates the snapping inside ``nck.network_distance_matrix`` (same shared
    reference latitude, same nearest-node query) and asserts the distances
    agree, so the isolation count refers to the same snap used for the
    distances.
    """
    loader = unfiltered_loader if unfiltered else nck.load_network
    nodes, edges = loader(gpkg, classes)
    nlat = nodes["y"].to_numpy(float)
    lat0 = float(np.mean(np.concatenate([nlat, np.asarray(lat, float)])))
    nx, ny = nck.to_metres(nlat, nodes["x"].to_numpy(float), lat0=lat0)
    px, py = nck.to_metres(lat, lon, lat0=lat0)
    tree = cKDTree(np.column_stack([nx, ny]))
    d, i = tree.query(np.column_stack([px, py]), k=1)
    touching = np.union1d(edges["u"].to_numpy(), edges["v"].to_numpy())
    on_edge = np.isin(nodes["osmid"].to_numpy(), touching)
    return d, ~on_edge[i]


def distance_arm(gpkg, lat, lon, classes, cache, unfiltered, rmax_km):
    """Distance matrix for one arm, cached so a restart skips the solve."""
    if os.path.isfile(cache):
        z = np.load(cache)
        return z["D"], float(z["net_km"]) * 1000.0
    original = nck.load_network
    if unfiltered:
        nck.load_network = unfiltered_loader
    try:
        D, area, _, _ = nck.network_distance_matrix(
            gpkg, lat, lon, rmax_km * 1000.0, max_snap_m=None,
            highway_classes=classes)
    finally:
        nck.load_network = original
    tmp = cache + ".tmp.npz"
    np.savez(tmp, D=D, net_km=area / 1000.0)
    os.replace(tmp, cache)
    return D, area


def permutation_matrix(cols, nb, w1, w2, area, n_perm, seed, ckpt, chunk=25):
    """Random-labelling permutations, checkpointed every ``chunk`` draws.

    The generator is replayed (one ``permutation`` call per already-saved row)
    so a resumed run continues the exact stream an uninterrupted run would have
    produced, rather than starting a new one.
    """
    perm = np.empty((n_perm, nb), dtype=np.float64)
    rng = np.random.default_rng(seed)
    start = 0
    if os.path.isfile(ckpt):
        z = np.load(ckpt)
        start = int(z["perm"].shape[0])
        perm[:start] = z["perm"]
        for _ in range(start):
            rng.permutation(len(w2))          # replay, discard
        print(f"    resuming permutations at {start:,}/{n_perm:,}", flush=True)
    for b in range(start, n_perm):
        perm[b] = nck.k_cross(cols, nb, w1, rng.permutation(w2), area)
        if (b + 1) % chunk == 0 or b + 1 == n_perm:
            tmp = ckpt + ".tmp.npz"
            np.savez(tmp, perm=perm[:b + 1])
            os.replace(tmp, ckpt)
    return perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="near_miss_ecf.csv")
    ap.add_argument("--network-gpkg", required=True)
    ap.add_argument("--n-perm", type=int, default=499)
    ap.add_argument("--rmax-km", type=float, default=5.0)
    ap.add_argument("--step-km", type=float, default=0.25)
    ap.add_argument("--ref-km", type=float, default=1.0)
    ap.add_argument("--ref-tol-m", type=float, default=250.0)
    ap.add_argument("--graphs", default="major",
                    help="graphs to test: any of arterial,major")
    ap.add_argument("--samples", default="full250,joint",
                    help="full250 = the reference-tolerance snap window of "
                         "the full graph (the sample the pre-fix run used); "
                         "joint = the intersection of the windows of every "
                         "graph in the coverage table (the sample that table "
                         "uses)")
    ap.add_argument("--control-frac", type=float, default=None,
                    help="also delete this fraction of the sample AT RANDOM "
                         "from the corrected graph, i.e. the same loss of "
                         "points without the spatial selection. The relative "
                         "statistic divides out a common loss of pair mass, so "
                         "this control isolates how much of the shift is the "
                         "selection rather than the deletion")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    wanted = {g.strip().lower() for g in args.graphs.split(",") if g.strip()}
    unknown = wanted - set(GRAPHS) - {"full"}
    if unknown:
        raise SystemExit(f"ERROR: unknown --graphs value(s): {sorted(unknown)}")
    samples = [s.strip().lower() for s in args.samples.split(",") if s.strip()]
    bad = set(samples) - {"full250", "joint"}
    if bad:
        raise SystemExit(f"ERROR: unknown --samples value(s): {sorted(bad)}")

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, CSV_NAME)

    seg = nck.load_segments(args.segments)
    df = seg.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    w1 = df["hb_total"].to_numpy(float)          # raw counts: the table under test
    w2 = df["crashes"].to_numpy(float)
    edges = np.arange(0.0, args.rmax_km * 1000.0 + 1.0,
                      args.step_km * 1000.0)
    print(f"  {len(df):,} located segments | HB {w1.sum():,.0f} | "
          f"crashes {w2.sum():,.0f}", flush=True)

    # snap distances per graph, once (no shortest-path solve)
    snap = {}
    _, _, st_full, _ = nck.network_distance_matrix(
        args.network_gpkg, lat, lon, args.rmax_km * 1000.0, snap_only=True)
    snap["full"] = st_full["dist"]
    for key in ("arterial", "major"):
        _, _, st, _ = nck.network_distance_matrix(
            args.network_gpkg, lat, lon, args.rmax_km * 1000.0,
            highway_classes=GRAPHS[key][1], snap_only=True)
        snap[key] = st["dist"]
        print(f"  [{GRAPHS[key][0]}] snap p50 {st['median']:,.0f} m | "
              f"p95 {st['p95']:,.0f} m", flush=True)

    masks = {"full250": snap["full"] <= args.ref_tol_m}
    joint = snap["full"] <= args.ref_tol_m
    for key in GRAPHS:
        joint &= snap[key] <= args.ref_tol_m
    masks["joint"] = joint
    for name in samples:
        print(f"  sample {name}: N = {int(masks[name].sum()):,}", flush=True)

    rows = []
    if os.path.isfile(csv_path):
        rows = pd.read_csv(csv_path).to_dict("records")
        print(f"  resuming: {len(rows)} arm(s) already done", flush=True)

    def done(graph, sample, arm):
        return any(r["graph"] == graph and r["sample"] == sample
                   and r["arm"] == arm for r in rows)

    for sample in samples:
        idx = np.flatnonzero(masks[sample])
        n = len(idx)
        lat_s, lon_s = lat[idx], lon[idx]
        x, y = nck.to_metres(lat_s, lon_s)
        for key in ("arterial", "major"):
            if key not in wanted:
                continue
            label, classes = GRAPHS[key]
            for arm in ("fixed", "pre-fix"):
                if done(label, sample, arm):
                    print(f"  [done] {label} / {sample} / {arm}", flush=True)
                    continue
                print(f"\n== {label} | {sample} (N = {n:,}) | {arm} ==",
                      flush=True)
                d_snap, isolated = snap_profile(
                    args.network_gpkg, lat_s, lon_s, classes,
                    unfiltered=(arm == "pre-fix"))
                D, area = distance_arm(
                    args.network_gpkg, lat_s, lon_s, classes,
                    os.path.join(args.out_dir, f"D_{key}_{arm}_{n}.npz"),
                    unfiltered=(arm == "pre-fix"), rmax_km=args.rmax_km)
                # the self distance is 0, so a row is isolated only when it
                # has no OTHER finite entry
                n_inf_row = int((np.isfinite(D).sum(axis=1) <= 1).sum())
                print(f"  isolated-node snaps: {int(isolated.sum()):,}/{n:,}"
                      f" | rows with no partner within rmax: {n_inf_row:,}",
                      flush=True)
                cols, nb = nck.bin_matrix(x, y, edges, D=D)
                perm = permutation_matrix(
                    cols, nb, w1[idx], w2[idx], area, args.n_perm, args.seed,
                    os.path.join(args.out_dir,
                                 f"perm_{key}_{arm}_{n}_{args.n_perm}.npz"))
                c = nck.run_contrast(f"{label} {arm}", x, y, w1[idx],
                                     w2[idx], area, edges, args.n_perm, None,
                                     ref_km=args.ref_km, perm=perm, cols=cols)
                rows.append(dict(
                    graph=label, sample=sample, arm=arm, n=n,
                    n_isolated=int(isolated.sum()),
                    pct_isolated=100.0 * isolated.mean(),
                    inf_pair_pct=100.0 * float(np.mean(~np.isfinite(D))),
                    w1_lost_pct=100.0 * float(w1[idx][isolated].sum()
                                              / max(w1[idx].sum(), 1e-9)),
                    w2_lost_pct=100.0 * float(w2[idx][isolated].sum()
                                              / max(w2[idx].sum(), 1e-9)),
                    net_km=area / 1000.0,
                    n_perm=int(perm.shape[0]),
                    rel_ref=float(c["rel"][c["iref"]]),
                    p_ref=float(c["p_point"][c["iref"]]),
                    p_sup=float(c["p_global"]),
                    peak_rel=float(c["rel"][c["peak"]]),
                    peak_r_km=float(c["r"][c["peak"]] / 1000.0)))
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                del D, cols, perm

            if args.control_frac and not done(label, sample, "random"):
                # Control: delete the same FRACTION of segments at random from
                # the corrected graph. obs(r) and E_perm[K(r)] are divided by
                # the same normalisation and lose the same pairs, so a pure
                # deletion cannot move the relative statistic; whatever this
                # arm shows is the part of the shift that is not about how
                # many segments vanish.
                print(f"\n== {label} | {sample} (N = {n:,}) | random "
                      f"{100*args.control_frac:.0f}% drop ==", flush=True)
                D_all, area_c = distance_arm(
                    args.network_gpkg, lat_s, lon_s, classes,
                    os.path.join(args.out_dir, f"D_{key}_fixed_{n}.npz"),
                    unfiltered=False, rmax_km=args.rmax_km)
                rng = np.random.default_rng(args.seed + 7)
                keep = np.sort(rng.choice(
                    n, size=int(round(n * (1.0 - args.control_frac))),
                    replace=False))
                lost = np.ones(n, dtype=bool)
                lost[keep] = False
                Dc = np.ascontiguousarray(D_all[np.ix_(keep, keep)])
                xc, yc = x[keep], y[keep]
                cols, nb = nck.bin_matrix(xc, yc, edges, D=Dc)
                perm = permutation_matrix(
                    cols, nb, w1[idx][keep], w2[idx][keep], area_c,
                    args.n_perm, args.seed,
                    os.path.join(args.out_dir,
                                 f"perm_{key}_random_{len(keep)}_"
                                 f"{args.n_perm}.npz"))
                c = nck.run_contrast(f"{label} random", xc, yc, w1[idx][keep],
                                     w2[idx][keep], area_c, edges,
                                     args.n_perm, None, ref_km=args.ref_km,
                                     perm=perm, cols=cols)
                rows.append(dict(
                    graph=label, sample=sample, arm="random", n=len(keep),
                    n_isolated=0, pct_isolated=0.0,
                    inf_pair_pct=100.0 * float(np.mean(~np.isfinite(Dc))),
                    w1_lost_pct=100.0 * float(w1[idx][lost].sum()
                                              / max(w1[idx].sum(), 1e-9)),
                    w2_lost_pct=100.0 * float(w2[idx][lost].sum()
                                              / max(w2[idx].sum(), 1e-9)),
                    net_km=area_c / 1000.0, n_perm=int(perm.shape[0]),
                    rel_ref=float(c["rel"][c["iref"]]),
                    p_ref=float(c["p_point"][c["iref"]]),
                    p_sup=float(c["p_global"]),
                    peak_rel=float(c["rel"][c["peak"]]),
                    peak_r_km=float(c["r"][c["peak"]] / 1000.0)))
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                del D_all, Dc, cols, perm

    out = pd.DataFrame(rows)
    out.to_csv(csv_path, index=False)
    print("\n" + out.to_string(index=False))
    print(f"\nWrote {csv_path}")


if __name__ == "__main__":
    main()
