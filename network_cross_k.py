#!/usr/bin/env python
"""
Spatial association between hard-braking events and police-reported crashes
===========================================================================

Implements the spatial-association test of Park, Kim & Kim (2023, TRIP 19:100830),
who extend Heinrich's law from event-frequency ratios to a statement about
*location*: near-miss and police-reported crash patterns share statistically
significant spatial association along the road network (tested there with a
network cross K-function).

Here the same question is posed on the South East Queensland segment network.
Segment midpoints are recovered from the snapped hard-braking events
(mean of SnappedLatitude/SnappedLongitude per segment); each segment then
carries two marks: its hard-braking count (w1) and its observed crash count
(w2). The marked cross-K function is

    K12(r) = A / (N1 * N2) * sum_i sum_{j != i} w1_i * w2_j * 1{d_ij <= r}

with N_k = sum w_k, A the convex-hull area of the analysed network, and d_ij
the planar (Euclidean) distance between segment midpoints, in metres.

Inference is by random labelling: crash counts are permuted across segment
locations B times, holding the hard-braking surface and the crash-count
distribution fixed. The observed curve is compared with the pointwise
envelope, and a sup-statistic gives a single p-value for "crashes concentrate
where hard braking concentrates". Edge effects: no edge correction is applied,
and the observed statistic is therefore only ever compared with an envelope
computed by the *identical* estimator, never with the theoretical pi*r^2.

Also reported (Heinrich's-law frequency side):
  * HB:crash frequency ratio for each severity tier;
  * hotspot concordance -- share of crashes captured by the top decile of
    segments ranked by hard-braking count, and its lift over the network mean;
  * Spearman rank correlation between segment HB and crash counts.

Outputs (written to --out-dir, i.e. the paper folder):
  network_cross_k.csv           per-lag curves, envelopes and p-values (long)
  network_cross_k_summary.csv   one row per contrast
  network_cross_k.tex           Table tab:crossk (booktabs)
  network_cross_k.png           L_cross(r) - r against the envelope

Usage
-----
  python -u network_cross_k.py \
      --segments near_miss_hb_ecf.csv \
      --network-gpkg SEQ_maps/speed_mapped.gpkg --max-snap-m 250 \
      [--exposure-csv seg_exposure.csv] --out-dir .

Marks are counts divided by exposure: AADT x segment length by default, or a
per-segment telemetry exposure table (`--exposure-csv`, columns segment id +
n_points/gps_points) when fleet penetration is expected to vary by segment.
The table may be keyed on segment_id (sections) or the unique row id; the join
tries both and reports which matched.

Data notes
----------
The events file must carry a segment identifier and snapped coordinates.
Column names are auto-detected (see SEG_CANDS/LAT_CANDS/LON_CANDS); the first
chunk's actual header is echoed so a mismatch is diagnosable from the job log.
"""

import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:          # headless pilots can run without matplotlib
    plt = None
    HAS_MPL = False

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
SEG_CANDS = ["segment_id", "segmentid", "segment", "seg_id", "seggid",
             "road_segment_id", "roadsegmentid", "id", "hom_sec_id",
             "element_id", "link_id", "edge_id"]
LAT_CANDS = ["SnappedLatitude", "snapped_latitude", "latitude", "lat", "y"]
LON_CANDS = ["SnappedLongitude", "snapped_longitude", "longitude", "lon",
             "lng", "x"]
CAT_CANDS = ["Category", "category", "hb_category", "Severity"]

# segment-table column candidates per severity tier
SEG_TIER_COLS = {
    "HB total": ["HB_Total", "hb_total", "nm_braking", "nm_total"],
    "HB critical+extreme": None,       # built from the two columns below
    "HB candidate": ["HB_Hard-Braking Candidate", "hb_candidate",
                     "nm_braking"],
}
SEG_CRIT_COLS = ["HB_Critical-Likely", "hb_critical"]
SEG_EXTR_COLS = ["HB_Extreme", "hb_extreme"]
SEG_CRASH_COLS = ["ObsCrashes", "ObsCrashes_5yr", "Obs_Crashes", "crashes"]
# segment-level centroid columns, when the table already carries geometry
SEG_CENTROID_LAT = ["centroid_lat", "lat", "latitude", "y_coord", "y"]
SEG_CENTROID_LON = ["centroid_lon", "lon", "longitude", "x_coord", "x"]


class MissingSegmentId(Exception):
    """Raised when the events file carries no usable segment identifier."""


def find_col(columns, candidates):
    """Case-insensitive column lookup; None when absent."""
    lower = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        hit = lower.get(cand.strip().lower())
        if hit is not None:
            return hit
    return None


# ----------------------------------------------------------------------
# 1. SEGMENT MIDPOINTS FROM SNAPPED EVENTS
# ----------------------------------------------------------------------
def _norm_id(s):
    """Normalise identifiers to canonical integer strings.

    Never round-trips through float: the Hom_Sec ids are 20-digit integers and
    float64 keeps only ~17 significant digits, which silently collapses
    distinct segments into the same key.
    """
    out = []
    for v in s.astype(str):
        v = v.strip()
        if v.endswith(".0"):
            v = v[:-2]
        try:
            out.append(str(int(v)))
        except (TypeError, ValueError):
            try:                       # scientific notation, e.g. 1.6e+19
                out.append(str(int(float(v))))
            except (TypeError, ValueError, OverflowError):
                out.append(v)
    return pd.Series(out, index=s.index, dtype=object)


def load_event_points(path, chunk=1_000_000, max_events=None):
    """Aggregate snapped event coordinates to one midpoint per segment."""
    head = pd.read_csv(path, nrows=5, low_memory=False)
    cols = list(head.columns)
    print(f"  events header ({len(cols)} cols): {cols}", flush=True)

    seg_col = find_col(cols, SEG_CANDS)
    lat_col = find_col(cols, LAT_CANDS)
    lon_col = find_col(cols, LON_CANDS)
    cat_col = find_col(cols, CAT_CANDS)
    if lat_col is None or lon_col is None:
        raise SystemExit(
            "ERROR: could not identify coordinate columns.\n"
            f"  latitude found  : {lat_col}\n"
            f"  longitude found : {lon_col}\n"
            "  Add the real names to LAT_CANDS/LON_CANDS at the top of "
            "network_cross_k.py and re-run."
        )
    if seg_col is None:
        raise MissingSegmentId(
            "The events file has coordinates but no segment identifier, so "
            "events cannot be aggregated to segments.\n"
            f"  header: {cols}\n"
            "  Fix by supplying segment locations directly:\n"
            "    --segment-points seg_points.csv   (columns: segment_id, lon, lat)\n"
            "  or add the real id column name to SEG_CANDS and re-run."
        )
    print(f"  using segment='{seg_col}', lat='{lat_col}', lon='{lon_col}', "
          f"category='{cat_col}'", flush=True)

    usecols = [seg_col, lat_col, lon_col]
    if cat_col is not None:
        usecols.append(cat_col)

    frames = []
    seen = 0
    reader = pd.read_csv(path, usecols=usecols, chunksize=chunk,
                         low_memory=False)
    for part in reader:
        seen += len(part)
        part = part.rename(columns={seg_col: "seg", lat_col: "lat",
                                    lon_col: "lon"})
        part = part.dropna(subset=["lat", "lon"])
        part["seg"] = _norm_id(part["seg"])
        agg = {"n": ("lat", "size"), "slat": ("lat", "sum"),
               "slon": ("lon", "sum")}
        if cat_col is not None:
            cat = part[cat_col].astype(str).str.strip().str.lower()
            part = part.assign(_crit=cat.eq("critical-likely").astype(float),
                               _extr=cat.eq("extreme").astype(float))
            agg["n_crit"] = ("_crit", "sum")
            agg["n_extr"] = ("_extr", "sum")
        frames.append(part.groupby("seg").agg(**agg))
        if max_events is not None and seen >= max_events:
            print(f"  stopping at --max-events {max_events:,}")
            break

    pts = pd.concat(frames).groupby(level=0).sum()
    pts["lat"] = pts["slat"] / pts["n"]
    pts["lon"] = pts["slon"] / pts["n"]
    pts = pts.rename(columns={"n": "n_events"})
    for c in ("n_crit", "n_extr"):
        if c not in pts.columns:
            pts[c] = 0.0
    print(f"  {seen:,} events -> {len(pts):,} located segments", flush=True)
    return pts.reset_index().rename(columns={"index": "seg_key", "seg": "seg_key"})


# ----------------------------------------------------------------------
# 2. SEGMENT TABLE
# ----------------------------------------------------------------------
def load_segment_points(path):
    """Read segment locations from a CSV of segment_id, lon, lat.

    Preferred input when the events file carries no segment identifier: the
    location of each Hom_Sec segment is taken from the source geometry export
    rather than inferred from event means.
    """
    df = pd.read_csv(path, low_memory=False)
    cols = list(df.columns)
    id_col = find_col(cols, ["segment_id", "Segment_ID", "ID", "id"]) or cols[0]
    lon_col = find_col(cols, LON_CANDS)
    lat_col = find_col(cols, LAT_CANDS)
    if lon_col is None or lat_col is None:
        raise SystemExit(f"ERROR: {path} needs lon/lat columns; found {cols}")
    lon = pd.to_numeric(df[lon_col], errors="coerce")
    lat = pd.to_numeric(df[lat_col], errors="coerce")
    out = pd.DataFrame({"seg_key": _norm_id(df[id_col]),
                        "lon": lon, "lat": lat}).dropna(subset=["lon", "lat"])
    print(f"  segment points: {len(out):,} located segments from {path}",
          flush=True)
    return out


def load_segments(path, exposure_csv=None, exposure_col=None):
    df = pd.read_csv(path, low_memory=False)
    cols = list(df.columns)
    id_col = find_col(cols, ["segment_id", "Segment_ID", "ID"]) or cols[0]
    crash_col = find_col(cols, SEG_CRASH_COLS)
    if crash_col is None:
        raise SystemExit(f"ERROR: no crash-count column in {path}")

    out = pd.DataFrame({"seg_key": _norm_id(df[id_col])})
    # segment_id repeats across sub-rows of one section, so keep the unique row
    # id too: exposure tables may be keyed on either.
    row_col = find_col(cols, ["ID", "row_id", "obs_id"])
    if row_col is not None and row_col != id_col:
        out["row_key"] = _norm_id(df[row_col])
    out["crashes"] = pd.to_numeric(df[crash_col], errors="coerce").fillna(0.0)

    total_col = find_col(cols, SEG_TIER_COLS["HB total"])
    cand_col = find_col(cols, SEG_TIER_COLS["HB candidate"])
    crit_col = find_col(cols, SEG_CRIT_COLS)
    extr_col = find_col(cols, SEG_EXTR_COLS)

    def num(c):
        return (pd.to_numeric(df[c], errors="coerce").fillna(0.0)
                if c is not None else pd.Series(0.0, index=df.index))

    out["hb_total"] = num(total_col)
    out["hb_cand"] = num(cand_col if cand_col is not None else total_col)
    out["hb_crit"] = num(crit_col)
    out["hb_extr"] = num(extr_col)
    out["hb_severe"] = out["hb_crit"] + out["hb_extr"]

    # Exposure for rate marks: daily vehicle-km = AADT * length (km).
    aadt_col = find_col(cols, ["AADT", "aadt"])
    len_col = find_col(cols, ["segment_length_m", "length_m", "seg_len_km",
                              "segment_length"])
    if aadt_col is not None and len_col is not None:
        ln = pd.to_numeric(df[len_col], errors="coerce")
        km = ln if len_col in ("seg_len_km",) else ln / 1000.0
        out["exposure"] = pd.to_numeric(df[aadt_col], errors="coerce") * km
        out["exposure_kind"] = "vmt"
        print(f"  exposure (AADT x km): median "
              f"{out['exposure'].median():,.0f} veh-km/day", flush=True)
    else:
        out["exposure_kind"] = "none"
        print("  exposure: AADT/length not found -> rate marks unavailable",
              flush=True)

    # Telemetry exposure overrides the road-traffic proxy. Road AADT is the
    # wrong denominator for hard braking: telematics penetration varies by
    # segment, so dividing fleet events by road volume injects denominator
    # noise that attenuates the association.
    if exposure_csv:
        e = pd.read_csv(exposure_csv, low_memory=False)
        ecols = list(e.columns)
        eid = find_col(ecols, ["segment_id", "Segment_ID", "seg_key", "ID",
                              "Hom_Sec_ID"]) or ecols[0]
        eval_ = exposure_col or find_col(
            ecols, ["n_points", "gps_points", "exposure", "trips",
                    "veh_km", "vmt"])
        if eval_ is None:
            raise SystemExit(f"ERROR: no exposure column in {exposure_csv}; "
                             f"expected one of n_points/gps_points/trips")
        tab = pd.DataFrame({"k": _norm_id(e[eid]),
                            "v": pd.to_numeric(e[eval_], errors="coerce")})
        tab = tab.groupby("k", as_index=False)["v"].sum()
        lookup = dict(zip(tab["k"], tab["v"]))
        # the export may be keyed on segment_id (sections, shared by sub-rows)
        # or on the unique row id; take whichever matches more segments
        cands = [("segment_id", out["seg_key"])]
        if "row_key" in out.columns:
            cands.append(("row id", out["row_key"]))
        best = None
        for label, series in cands:
            mapped = series.map(lookup)
            hit = int(mapped.notna().sum())
            if best is None or hit > best[1]:
                best = (mapped, hit, label)
        mapped, n_hit, key_label = best
        print(f"  exposure from telemetry '{eval_}' "
              f"({os.path.basename(exposure_csv)}) joined on {key_label}: "
              f"matched {n_hit:,}/{len(out):,} segments", flush=True)
        if n_hit == 0:
            raise SystemExit("ERROR: the exposure table's segment ids match "
                             "no segment; check id formats (_norm_id handles "
                             "floats and scientific notation).")
        out["exposure"] = mapped
        out["exposure_kind"] = "gps"

    # Optional: the table may already carry segment centroids, in which case it
    # doubles as the location source (no event-to-segment join needed).
    clat = find_col(cols, SEG_CENTROID_LAT)
    clon = find_col(cols, SEG_CENTROID_LON)
    if clat is not None and clon is not None:
        out["lat"] = pd.to_numeric(df[clat], errors="coerce")
        out["lon"] = pd.to_numeric(df[clon], errors="coerce")
        print(f"  centroids found: '{clat}', '{clon}' "
              f"({out['lat'].notna().sum():,} located)", flush=True)

    print(f"  segments: {len(out):,} | crashes {out['crashes'].sum():,.0f} | "
          f"HB total {out['hb_total'].sum():,.0f} | "
          f"HB severe {out['hb_severe'].sum():,.0f}", flush=True)
    return out


# ----------------------------------------------------------------------
# 3. GEOMETRY HELPERS
# ----------------------------------------------------------------------
def to_metres(lat, lon, lat0=None):
    """Local equirectangular projection; adequate over a ~200 km study area.

    ``lat0`` must be shared by every layer being compared: projecting nodes and
    points with different reference latitudes rescales x between the two sets
    and corrupts the point-to-network distances.
    """
    lat0 = float(np.mean(lat)) if lat0 is None else float(lat0)
    r = 6371000.0
    x = np.radians(lon) * r * np.cos(np.radians(lat0))
    y = np.radians(lat) * r
    return x, y


def convex_hull_area(x, y):
    """Andrew monotone chain; returns area in m^2 of the point set's hull."""
    pts = sorted(set(zip(np.round(x, 1), np.round(y, 1))))
    if len(pts) < 3:
        return float("nan")

    def half(points):
        h = []
        for p in points:
            while len(h) >= 2:
                (x1, y1), (x2, y2) = h[-2], h[-1]
                if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                    h.pop()
                else:
                    break
            h.append(p)
        return h

    lower, upper = half(pts), half(pts[::-1])
    hull = lower[:-1] + upper[:-1]
    a = 0.0
    for i in range(len(hull)):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % len(hull)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


# ----------------------------------------------------------------------
# 3b. NETWORK SHORTEST-PATH DISTANCES (OSM GRAPH)
# ----------------------------------------------------------------------
def load_network(gpkg, highway_classes=None):
    """Read the OSM nodes/edges layer of a GeoPackage (no geo stack needed).

    ``highway_classes`` restricts edges to those OSM classes, which is how the
    coverage sensitivity run simulates a less complete road graph.
    """
    import sqlite3
    con = sqlite3.connect(gpkg)
    try:
        nodes = pd.read_sql_query("SELECT osmid, x, y FROM nodes", con)
        if highway_classes:
            q = ("SELECT u, v, length FROM edges WHERE highway IN (%s)"
                 % ",".join("?" * len(highway_classes)))
            edges = pd.read_sql_query(q, con,
                                      params=list(highway_classes))
        else:
            edges = pd.read_sql_query("SELECT u, v, length FROM edges", con)
        if highway_classes:
            # a filtered graph has no nodes off the kept edges: snapping to
            # them would land on isolated nodes and silently lose the segment
            keep_nodes = set(edges["u"]) | set(edges["v"])
            nodes = nodes[nodes["osmid"].isin(keep_nodes)]
    finally:
        con.close()
    nodes = nodes.dropna(subset=["x", "y"])
    return nodes, edges


def network_distance_matrix(gpkg, lat, lon, rmax_m, chunk=128,
                            max_snap_m=None, highway_classes=None,
                            snap_only=False):
    """Shortest-path distance (m) between points snapped to the road graph.

    Returns (D, total_network_length, snap_stats). Distances beyond ``rmax_m``
    and unreachable pairs are +inf, which the lag binning drops automatically.
    Normalisation uses total network length, the network analogue of the planar
    study-area normalisation.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    nodes, edges = load_network(gpkg, highway_classes=highway_classes)
    nlat = nodes["y"].to_numpy(float)
    lat0 = float(np.mean(np.concatenate([nlat, np.asarray(lat, dtype=float)])))
    nx, ny = to_metres(nlat, nodes["x"].to_numpy(float), lat0=lat0)
    ids = nodes["osmid"].to_numpy()
    print(f"  network: {len(nodes):,} nodes, {len(edges):,} edges", flush=True)

    pos = pd.Series(np.arange(len(nodes)), index=ids)
    iu = pos.reindex(edges["u"].to_numpy()).to_numpy()
    iv = pos.reindex(edges["v"].to_numpy()).to_numpy()
    w = pd.to_numeric(edges["length"], errors="coerce").to_numpy(float)
    ok = np.isfinite(w) & (w > 0) & np.isfinite(iu) & np.isfinite(iv)
    iu, iv, w = iu[ok].astype(np.int64), iv[ok].astype(np.int64), w[ok]

    # parallel edges must keep the MINIMUM weight, not a summed one
    e = pd.DataFrame({"i": np.r_[iu, iv], "j": np.r_[iv, iu],
                      "w": np.r_[w, w]})
    e = e.groupby(["i", "j"], as_index=False)["w"].min()
    graph = coo_matrix((e["w"].to_numpy(), (e["i"].to_numpy(), e["j"].to_numpy())),
                       shape=(len(nodes), len(nodes))).tocsr()
    total_length = float(w.sum())
    print(f"  network: total length {total_length/1000:,.0f} km", flush=True)

    # snap each analysis point to its nearest network node
    px, py = to_metres(lat, lon, lat0=lat0)
    tree = cKDTree(np.column_stack([nx, ny]))
    snap_d, snap_i = tree.query(np.column_stack([px, py]), k=1)
    print(f"  snap distance: median {np.median(snap_d):.1f} m, "
          f"p95 {np.percentile(snap_d, 95):.1f} m, "
          f"max {snap_d.max():.1f} m", flush=True)

    if snap_only:
        # snapping only: skip the shortest-path solve entirely
        stats = dict(median=float(np.median(snap_d)),
                     p95=float(np.percentile(snap_d, 95)),
                     mx=float(snap_d.max()), dist=snap_d)
        return None, total_length, stats, np.ones(len(snap_d), dtype=bool)

    uniq, inv = np.unique(snap_i, return_inverse=True)
    m = len(uniq)
    print(f"  shortest paths between {m:,} distinct snap nodes "
          f"({chunk} sources per pass, limit {rmax_m/1000:g} km)", flush=True)
    Du = np.empty((m, m), dtype=np.float32)
    for start in range(0, m, chunk):
        sl = slice(start, min(start + chunk, m))
        d = dijkstra(graph, directed=False, indices=uniq[sl],
                     limit=float(rmax_m))
        Du[sl] = d[:, uniq]
        if start == 0 or (start // chunk) % 10 == 0:
            print(f"    {min(start + chunk, m):,}/{m:,} sources", flush=True)

    D = Du[np.ix_(inv, inv)]
    snap_stats = dict(median=float(np.median(snap_d)),
                      p95=float(np.percentile(snap_d, 95)),
                      mx=float(snap_d.max()), dist=snap_d)
    keep = np.ones(len(snap_d), dtype=bool)
    if max_snap_m is not None:
        keep = snap_d <= float(max_snap_m)
        print(f"  snap filter <= {max_snap_m:g} m keeps {keep.sum():,}/"
              f"{len(keep):,} points ({100*keep.mean():.1f}%)", flush=True)
    if snap_only:
        return None, total_length, snap_stats, keep
    return D, total_length, snap_stats, keep


# ----------------------------------------------------------------------
# 4. MARKED CROSS-K WITH RANDOM-LABELLING ENVELOPE
# ----------------------------------------------------------------------
def bin_matrix(x, y, edges, D=None):
    """Per-point bin index of every other point (int8), self marked as nb.

    Distances come from ``D`` (network shortest paths) when supplied, otherwise
    from planar Euclidean distance between the points.
    """
    n = len(x)
    nb = len(edges) - 1
    if nb > 126:
        raise SystemExit("ERROR: too many distance bins for int8 storage")
    cols = np.empty((n, n), dtype=np.int8)
    for i in range(n):
        d = D[i] if D is not None else np.hypot(x - x[i], y - y[i])
        idx = np.searchsorted(edges, d, side="right") - 1
        idx = np.clip(idx, 0, nb)          # d below first edge -> 0
        idx[i] = nb                        # self pair, discarded below
        cols[i] = idx.astype(np.int8)
    return cols, nb


def k_cross(cols, nb, w1, w2, area):
    """Cumulative weighted cross-K at each bin edge."""
    n = len(w1)
    total = np.zeros(nb + 1, dtype=np.float64)
    for i in range(n):
        contrib = w1[i] * w2
        contrib[i] = 0.0
        # bins marked nb (self) receive 0 weight, so minlength nb+1 is safe
        total += np.bincount(cols[i].astype(np.intp), weights=contrib,
                             minlength=nb + 1)
    n1, n2 = w1.sum(), w2.sum()
    if n1 <= 0 or n2 <= 0:
        raise SystemExit("ERROR: empty mark vector")
    cum = np.cumsum(total[:nb]) * area / (n1 * n2)
    return cum


def run_contrast(name, x, y, w1, w2, area, edges, n_perm, rng,
                 ref_km=1.0, D=None, perm=None, cols=None):
    """Observed curve against a random-labelling envelope.

    ``perm`` and ``cols`` let a caller supply an already-built permutation
    matrix and bin index instead of drawing them here; the resumable
    diagnostics use that to checkpoint the permutation stage, which is the part
    that outlives a job window on a large sample. Both default to None, which
    reproduces the original in-line behaviour exactly.
    """
    if cols is None:
        cols, nb = bin_matrix(x, y, edges, D=D)
    else:
        nb = len(edges) - 1
    obs = k_cross(cols, nb, w1, w2, area)
    r = edges[1:]
    l_obs = np.sqrt(np.maximum(obs, 0.0) / np.pi) - r

    if perm is None:
        perm = np.empty((n_perm, nb), dtype=np.float64)
        for b in range(n_perm):
            perm[b] = k_cross(cols, nb, w1, rng.permutation(w2), area)
    else:
        perm = np.asarray(perm, dtype=np.float64)
        n_perm = int(perm.shape[0])

    lo = np.percentile(perm, 2.5, axis=0)
    hi = np.percentile(perm, 97.5, axis=0)
    # Reported statistic: deviation from the random-labelling expectation.
    # On a road network the planar L(r)-r baseline does not hold (the r-ball of
    # a point on a line has length ~2r, not pi*r^2), so the curve is summarised
    # against its own permutation mean instead of a theoretical baseline.
    k_mean = perm.mean(axis=0)
    dev = obs - k_mean
    dev_lo = lo - k_mean
    dev_hi = hi - k_mean
    # Scale-free version: deviation as a fraction of the permutation mean.
    # Required once marks are rates, where the absolute K has no useful units.
    safe = np.where(k_mean > 0, k_mean, np.nan)
    rel = dev / safe
    rel_lo = dev_lo / safe
    rel_hi = dev_hi / safe
    rel = np.nan_to_num(rel)
    rel_lo = np.nan_to_num(rel_lo)
    rel_hi = np.nan_to_num(rel_hi)
    # one-sided: is the observed curve above the random-labelling envelope?
    ge = (perm >= obs[None, :]).sum(axis=0)
    p_point = (1.0 + ge) / (1.0 + n_perm)

    l_lo = np.sqrt(np.maximum(lo, 0.0) / np.pi) - r
    l_hi = np.sqrt(np.maximum(hi, 0.0) / np.pi) - r

    # sup-statistic for a single global p-value: how far each permutation's
    # curve rises above the observed one at its best lag. p is the share of
    # permutations that match or exceed the observed curve anywhere.
    sup = np.max(perm - obs[None, :], axis=1)      # per permutation
    p_global = (1.0 + float((sup >= 0).sum())) / (1.0 + n_perm)

    peak = int(np.argmax(rel))
    iref = int(np.argmin(np.abs(r - ref_km * 1000.0)))
    print(f"  [{name}] peak rel = {100*rel[peak]:,.1f}% at {r[peak]/1000:.2f} km "
          f"(envelope {100*rel_lo[peak]:,.1f}..{100*rel_hi[peak]:,.1f}%); "
          f"p_global = {p_global:.4f}; p({ref_km:g} km) = {p_point[iref]:.4f}; "
          f"rel at {ref_km:g} km = {100*rel[iref]:,.1f}%", flush=True)
    return dict(name=name, r=r, k_obs=obs, k_mean=k_mean, dev=dev,
                dev_lo=dev_lo, dev_hi=dev_hi, rel=rel, rel_lo=rel_lo,
                rel_hi=rel_hi, l_obs=l_obs, l_lo=l_lo, l_hi=l_hi,
                p_point=p_point, p_global=p_global, peak=peak, iref=iref)


# ----------------------------------------------------------------------
# 5. HEINRICH FREQUENCY-SIDE DESCRIPTORS
# ----------------------------------------------------------------------
def _spearman(a, b):
    """Rank correlation without a scipy dependency."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 3:
        return float("nan")
    ra = np.array(pd.Series(a).rank(), dtype=float)   # copy: avoid a
    rb = np.array(pd.Series(b).rank(), dtype=float)   # read-only view
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def heinrich_descriptors(df, mark_col):
    """HB:crash ratio, top-decile crash capture and lift, rank correlation."""
    hb, cr = df[mark_col].to_numpy(float), df["crashes"].to_numpy(float)
    n = len(df)
    ratio = hb.sum() / cr.sum() if cr.sum() > 0 else float("nan")

    order = np.argsort(-hb, kind="mergesort")
    k = int(round(0.1 * n))
    cap = cr[order[:k]].sum() / cr.sum() if cr.sum() > 0 else float("nan")
    lift = cap / (k / n) if k > 0 else float("nan")

    rho = _spearman(hb, cr)
    return dict(ratio=ratio, capture=cap, lift=lift, rho=rho, k=k,
                hb_total=float(hb.sum()), crash_total=float(cr.sum()),
                n_zero_hb=int((hb <= 0).sum()),
                n_zero_crash=int((cr <= 0).sum()))


# ----------------------------------------------------------------------
# 6. TEX / FIGURE OUTPUT
# ----------------------------------------------------------------------
def write_tex(path, rows, meta):
    lines = [
        "% Auto-generated by network_cross_k.py (spatial association test)",
        r"\begin{table}[!ht]",
        r"  \centering",
        r"  \caption{Spatial association between hard-braking events and "
        r"police-reported crashes: marked cross-$K$ test with random-labelling "
        r"envelopes. $N=%d$ located segments; $%d$ permutations; inter-segment "
        r"distances are %s.}"
        % (meta["n_points"], meta["n_perm"],
           meta.get("dist_label", "planar between midpoints")),
        r"  \label{tab:crossk}\small",
        r"  \begin{tabular}{lrrrrrrr}",
        r"    \toprule",
        r"    Contrast & Peak $(K_{\text{cross}}-E_{\text{perm}})/E_{\text{perm}}$ "
        r"(\%%) & $r$ at peak (km) "
        r"& $p$ (sup) & $p$ at %s km & HB:crash & Top-decile capture & Lift \\"
        % f"{meta.get('ref_km', 1.0):g}",
        r"    \midrule",
    ]
    for row in rows:
        lines.append(
            "    %s & %s & %.2f & %s & %s & %s & %s & %s \\\\"
            % (row["name"],
               f"{100*row['peak_rel']:,.1f}",
               row["peak_r_km"],
               f"{row['p_global']:.3f}",
               f"{row.get('p_ref', float('nan')):.3f}"
               if np.isfinite(row.get("p_ref", float("nan"))) else "--",
               f"{row['ratio']:,.1f}:1" if np.isfinite(row["ratio"]) else "--",
               f"{100*row['capture']:.1f}\\%" if np.isfinite(row["capture"]) else "--",
               f"{row['lift']:.2f}" if np.isfinite(row["lift"]) else "--")
        )
    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"",
        r"  \emph{Note:} $K_{\text{cross}}(r)-E_{\text{perm}}[K_{\text{cross}}(r)]>0$"
        r" means crashes lie closer to hard-braking mass than a random "
        r"relocation of the same crash counts would place them. The envelope "
        r"$p$-value is the one-sided sup-test "
        r"over all lags to %s km. The curve is normalised by %s, and marks are "
        r"%s. No edge correction is applied; the observed curve is compared "
        r"only with envelopes built by the identical estimator."
        % (f"{meta['rmax_km']:.1f}",
           meta.get("norm_label", "study area"),
           meta.get("mark_label", "raw counts")),
        r"\end{table}",
        "",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def write_figure(path, curves):
    if not curves:
        print("  [figure skipped] no contrast produced a curve")
        return
    if not HAS_MPL:
        print("  [figure skipped] matplotlib not installed")
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(4.6 * len(curves), 3.4),
                             sharey=True)
    if len(curves) == 1:
        axes = [axes]
    for ax, c in zip(axes, curves):
        r_km = c["r"] / 1000.0
        ax.fill_between(r_km, 100 * c["rel_lo"], 100 * c["rel_hi"],
                        color="0.82",
                        label="random-labelling 95% envelope")
        ax.plot(r_km, 100 * c["rel"], color="C3", lw=1.8, label="observed")
        ax.axhline(0.0, color="0.35", lw=0.8, ls=":")
        ax.set_title(c["name"], fontsize=9)
        ax.set_xlabel("network distance $r$ (km)")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(
        r"$(K_{\mathrm{cross}}(r)-E_{\mathrm{perm}})/E_{\mathrm{perm}}$ (\%)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------
# 7. MAIN
# ----------------------------------------------------------------------
def self_test(n=600, n_perm=199, seed=7):
    """Validate the estimator on synthetic patterns with known association."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10000.0, n)
    y = rng.uniform(0.0, 10000.0, n)
    area = 1.0e8
    edges = np.arange(0.0, 5001.0, 500.0)
    hot = ((x - 5000.0) ** 2 + (y - 5000.0) ** 2) < 2500.0 ** 2
    w1 = np.where(hot, 5.0, 1.0)
    w2_assoc = np.where(hot, 5.0, 1.0) * rng.uniform(0.5, 1.5, n)
    w2_indep = rng.uniform(0.5, 1.5, n)

    ok = True
    curves, rows = [], []
    for label, w2, expect in (
            ("associated (synthetic)", w2_assoc, "reject"),
            ("independent (synthetic)", w2_indep, "accept")):
        c = run_contrast(label, x, y, w1, w2, area, edges, n_perm, rng)
        passed = (c["p_global"] < 0.01) if expect == "reject" \
            else (c["p_global"] > 0.01)
        print(f"  self-test {label}: p_global={c['p_global']:.3f} "
              f"(expected to {expect}) -> {'PASS' if passed else 'FAIL'}",
              flush=True)
        ok = ok and passed
        curves.append(c)
        rows.append(dict(name=label, peak_dev=float(c["dev"][c["peak"]]),
                         peak_rel=float(c["rel"][c["peak"]]),
                         peak_r_km=c["r"][c["peak"]] / 1000.0,
                         p_global=c["p_global"], ratio=float("nan"),
                         capture=float("nan"), lift=float("nan")))

    out = os.path.join(tempfile.gettempdir(), "crossk_selftest")
    os.makedirs(out, exist_ok=True)
    write_tex(os.path.join(out, "network_cross_k.tex"), rows,
              dict(n_points=n, n_perm=n_perm, rmax_km=5.0))
    write_figure(os.path.join(out, "network_cross_k.png"), curves)
    print(f"  self-test outputs written to {out}", flush=True)
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", default="hard_braking_events_year.csv")
    ap.add_argument("--segments", default="near_miss_hb_ecf.csv")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--rmax-km", type=float, default=5.0)
    ap.add_argument("--step-km", type=float, default=0.25)
    ap.add_argument("--n-perm", type=int, default=499)
    ap.add_argument("--ref-km", type=float, default=1.0,
                    help="reference lag for the reported pointwise p-value")
    ap.add_argument("--raw-marks", action="store_true",
                    help="use raw counts instead of exposure-normalised "
                         "rates (default: divide both marks by AADT x length)")
    ap.add_argument("--exposure-csv", default=None,
                    help="per-segment telemetry exposure table "
                         "(segment id + n_points/gps_points); overrides the "
                         "AADT x length denominator")
    ap.add_argument("--exposure-col", default=None,
                    help="explicit exposure column name in --exposure-csv")
    ap.add_argument("--highway-classes", default=None,
                    help="comma-separated OSM highway classes to keep, e.g. "
                         "motorway,trunk,primary,secondary,tertiary")
    ap.add_argument("--max-snap-m", type=float, default=None,
                    help="drop analysis points farther than this from the "
                         "road network (network mode only)")
    ap.add_argument("--network-gpkg", default=None,
                    help="GeoPackage with OSM nodes/edges; switches from "
                         "planar distances to road-network shortest paths")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--max-points", type=int, default=None,
                    help="optional cap for a quick pilot run")
    ap.add_argument("--segment-points", default=None,
                    help="CSV with segment_id, lon, lat; use when the events "
                         "file has no segment identifier")
    ap.add_argument("--self-test", action="store_true",
                    help="validate the estimator on synthetic patterns and exit")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    rng = np.random.default_rng(args.seed)
    print("=" * 70)
    print("Spatial association test (marked cross-K, random labelling)")
    print("=" * 70, flush=True)

    seg = load_segments(args.segments, exposure_csv=args.exposure_csv,
                        exposure_col=args.exposure_col)
    pts = None
    if args.segment_points:
        pts = load_segment_points(args.segment_points)
    else:
        try:
            pts = load_event_points(args.events, max_events=args.max_events)
        except MissingSegmentId as err:
            if {"lat", "lon"} <= set(seg.columns) and seg["lat"].notna().sum() > 0:
                print("  events carry no segment id -> using the segment "
                      "table's own centroids as locations", flush=True)
            else:
                raise SystemExit(f"ERROR: {err}")

    if pts is None:
        df = seg.dropna(subset=["lat", "lon"]).copy()
    else:
        df = pts.merge(seg, on="seg_key", how="inner")
    cov_hb = df["hb_total"].sum() / max(seg["hb_total"].sum(), 1e-9)
    cov_cr = df["crashes"].sum() / max(seg["crashes"].sum(), 1e-9)
    if args.max_points is not None and len(df) > args.max_points:
        df = df.sample(args.max_points, random_state=args.seed)
        print(f"  piloted on a random {args.max_points:,}-segment subset")

    # Exposure-normalised marks: both responses divided by daily vehicle-km so
    # the statistic measures co-location of *risk*, not of traffic volume. Any
    # common scaling cancels in the permutation deviation, so the rates are used
    # as-is.
    expo = None
    if not args.raw_marks and "exposure" in df.columns:
        expo = df["exposure"].to_numpy(float)
        good = np.isfinite(expo) & (expo > 0)
        if not good.all():
            print(f"  dropping {int((~good).sum())} segments with no exposure",
                  flush=True)
            df = df[good].reset_index(drop=True)
            expo = expo[good]
        expo_label = ("per GPS point" if "exposure_kind" in df.columns
                      and (df["exposure_kind"] == "gps").any()
                      else "per vehicle-km")
        print(f"  marks: events and crashes {expo_label} "
              f"(median exposure {np.median(expo):,.1f})", flush=True)
    else:
        print("  marks: raw counts", flush=True)
    print(f"  matched segments: {len(df):,} | crash coverage "
          f"{100*cov_cr:.1f}% | HB coverage {100*cov_hb:.1f}%", flush=True)
    if len(df) < 100:
        raise SystemExit("ERROR: fewer than 100 matched segments; check the "
                         "segment-id join and the events file.")

    x, y = to_metres(df["lat"].to_numpy(float), df["lon"].to_numpy(float))
    D = None
    snap_stats = None
    if args.network_gpkg:
        D, area, snap_stats, keep = network_distance_matrix(
            args.network_gpkg, df["lat"].to_numpy(float),
            df["lon"].to_numpy(float), args.rmax_km * 1000.0,
            max_snap_m=args.max_snap_m,
            highway_classes=(args.highway_classes.split(",")
                             if args.highway_classes else None))
        if not keep.all():
            df = df[keep].reset_index(drop=True)
            D = D[np.ix_(keep, keep)]
            if expo is not None:
                expo = expo[keep]
            x, y = to_metres(df["lat"].to_numpy(float),
                             df["lon"].to_numpy(float))
        dist_label = "shortest-path distances on the OSM road network"
        norm_label = "total network length"
        print(f"  normalisation: network length {area/1000:,.0f} km",
              flush=True)
    else:
        area = convex_hull_area(x, y)
        dist_label = "planar distances between segment midpoints"
        norm_label = "the convex-hull study area"
        print(f"  study area (convex hull): {area/1e6:,.1f} km^2", flush=True)

    edges = np.arange(0.0, args.rmax_km * 1000.0 + 1.0,
                      args.step_km * 1000.0)
    crash_w = df["crashes"].to_numpy(float)
    crash_mark = crash_w if expo is None else crash_w / expo

    contrasts = [("Hard braking: total", "hb_total"),
                 ("Hard braking: critical + extreme", "hb_severe"),
                 ("Hard braking: candidate", "hb_cand")]

    curves, rows, long_rows = [], [], []
    seen_marks = {}
    for name, col in contrasts:
        w_raw = df[col].to_numpy(float)
        w = w_raw if expo is None else w_raw / expo
        if w_raw.sum() <= 0:
            print(f"  [skip] {name}: no events")
            continue
        sig = w_raw.tobytes()
        if sig in seen_marks:
            print(f"  [skip] {name}: identical to '{seen_marks[sig]}' "
                  f"(same source column)")
            continue
        seen_marks[sig] = name
        c = run_contrast(name, x, y, w, crash_mark, area, edges,
                         args.n_perm, rng, ref_km=args.ref_km, D=D)
        # frequency-side descriptors stay on raw counts (Heinrich ratios,
        # decile capture), so the table keeps its screening interpretation
        tmp = df.copy()
        tmp["_w"] = w_raw
        d = heinrich_descriptors(tmp, "_w")
        curves.append(c)
        rows.append(dict(name=name,
                         peak_dev=float(c["dev"][c["peak"]]),
                         peak_rel=float(c["rel"][c["peak"]]),
                         rel_ref=float(c["rel"][c["iref"]]),
                         peak_r_km=c["r"][c["peak"]] / 1000.0,
                         p_global=c["p_global"],
                         ref_km=float(c["r"][c["iref"]] / 1000.0),
                         p_ref=float(c["p_point"][c["iref"]]),
                         k_ref_m=float(c["dev"][c["iref"]]),
                         ratio=d["ratio"], capture=d["capture"],
                         lift=d["lift"]))
        for i, r in enumerate(c["r"]):
            long_rows.append(dict(contrast=name, r_km=r / 1000.0,
                                  K_cross=c["k_obs"][i],
                                  L_minus_r=c["l_obs"][i],
                                  envelope_lo=c["l_lo"][i],
                                  envelope_hi=c["l_hi"][i],
                                  p_point=c["p_point"][i]))

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(long_rows).to_csv(
        os.path.join(args.out_dir, "network_cross_k.csv"), index=False)

    summary = pd.DataFrame(rows)
    d_all = heinrich_descriptors(
        df.assign(_w=df["hb_total"].to_numpy(float)), "_w")
    summary = summary.assign(
        n_points=len(df), n_perm=args.n_perm, rho=d_all["rho"],
        crash_total=d_all["crash_total"], hb_total=d_all["hb_total"],
        coverage_crash=cov_cr,
        norm_value=area,
        norm_kind=("network length (m)" if D is not None
                   else "convex-hull area (m2)"))
    summary.to_csv(os.path.join(args.out_dir, "network_cross_k_summary.csv"),
                   index=False)

    write_tex(os.path.join(args.out_dir, "network_cross_k.tex"), rows,
              dict(n_points=len(df), n_perm=args.n_perm,
                   rmax_km=args.rmax_km, ref_km=args.ref_km,
                   dist_label=dist_label, norm_label=norm_label,
                   mark_label=("events and crashes " + expo_label
                               if expo is not None else "raw counts")))
    write_figure(os.path.join(args.out_dir, "network_cross_k.png"), curves)

    print("\nWrote network_cross_k.{csv,_summary.csv,tex,png} to "
          f"{os.path.abspath(args.out_dir)}", flush=True)
    print("Summary:")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
