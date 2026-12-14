#!/usr/bin/env python3
"""
Data provenance for model fits and the tables they feed.
========================================================
A number in the paper may only come from the data file it names. This module
makes that checkable instead of assumed: every fit carries the fingerprint of
the frame it was estimated on, every table written from fits copies that
fingerprint in, and `data_provenance.csv` keeps one row per artefact.

A fingerprint has two halves:

  * file identity   -- absolute path, size, mtime, SHA-256 of the file bytes
  * modelled sample -- rows and response totals actually used after cleaning

The two are deliberately separate: dropping rows with missing covariates is a
legitimate subset of the same file, whereas a different SHA-256 means a
different data extract altogether (e.g. the one-month window versus the
full-year table), and that must never be silent.

Usage
-----
    from provenance import fingerprint, stamp, frame_provenance
    fp = stamp(df, fingerprint("near_miss_hb_ecf_year.csv", df))
    ...
    "provenance": frame_provenance(df)      # carried by every fit
    attach(table, fit_source(fit))          # carried by every written table

    python provenance.py ../near_miss_hb_ecf_year.csv   # print a fingerprint
    python provenance.py --verify ../data_provenance.csv  # re-hash recorded files
"""
import hashlib
import os
import sys
import time

import pandas as pd

# The shared engine receipt lives at the project root; this package sits one
# level down so the parent has to be importable when run from hb_search/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcr_provenance as MP  # noqa: E402

HB_COL = "nm_total"
CRASH_COL = "ObsCrashes"


class ProvenanceError(RuntimeError):
    """Raised when a fit or table cannot be attributed to one data file."""


# --------------------------------------------------------------------------
def sha256_of(path, chunk=1 << 20):
    """SHA-256 of the file bytes (None if the file is unreadable)."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def frame_stats(df):
    """Rows and response totals of the modelled sample."""
    out = {"n_rows": int(len(df))}
    for key, col in (("hb_total", HB_COL), ("crash_total", CRASH_COL)):
        out[key] = int(df[col].sum()) if col in df.columns else None
    return out


def frame_digest(df):
    """SHA-256 over a frame's column names and cell values (index ignored)."""
    h = hashlib.sha256()
    h.update("".join(map(str, df.columns)).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def fingerprint(path, df=None):
    """Fingerprint `path`, optionally with the stats of the frame loaded from it."""
    path = os.path.abspath(str(path))
    try:
        st = os.stat(path)
        size, mtime = int(st.st_size), time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
    except OSError:
        size, mtime = None, None
    fp = {
        "data_file": os.path.basename(path),
        "data_path": path,
        "data_bytes": size,
        "data_mtime": mtime,
        "data_sha256": sha256_of(path),
    }
    if df is not None:
        fp.update(frame_stats(df))
        fp["frame_sha256"] = frame_digest(df)
    return fp


def describe(fp):
    """One-line human-readable provenance string."""
    if not fp:
        return "(no provenance recorded)"
    sha = (fp.get("data_sha256") or "unhashed")[:12]
    bits = [f"{fp.get('data_file')} (sha256 {sha}..."]
    if fp.get("n_rows") is not None:
        bits.append(f", N={fp['n_rows']:,}")
    if fp.get("hb_total") is not None:
        bits.append(f", HB={fp['hb_total']:,}")
    if fp.get("crash_total") is not None:
        bits.append(f", crashes={fp['crash_total']:,}")
    return "".join(bits) + ")"


# --------------------------------------------------------------------------
def fit_source(*fits, label=""):
    """Common fingerprint of several fits; fail if they came from different files."""
    provs = [f.get("provenance") for f in fits
             if isinstance(f, dict) and f.get("provenance")]
    if not provs:
        raise ProvenanceError(
            f"{label}: none of the fits carries a provenance record")
    shas = {p.get("data_sha256") for p in provs}
    if len(shas) > 1:
        raise ProvenanceError(
            f"{label}: fits mix data files "
            + ", ".join(sorted(str(p.get('data_file')) for p in provs)))
    # Fits computed on frames derived from the stamped one (a subset, df_e)
    # record the digest they actually used, so the CSV keeps that evidence.
    used = sorted({p["frame_sha256_used"] for p in provs
                   if p.get("frame_sha256_used")})
    if not used:
        return provs[0]
    out = dict(provs[0])
    out["frame_sha256_used"] = ";".join(used)
    return out


def stamp(df, fp):
    """Carry `fp` on the frame itself so it reaches every fit made from it."""
    df.attrs["provenance"] = fp
    return fp


def frame_provenance(df):
    """Fingerprint to record for a fit that consumed `df`.

    Returns `df`'s own stamp when the contents still match it. A frame derived
    from a stamped one — a subset, a fold, one with an engineered column — keeps
    the parent's file identity and gains `frame_sha256_used`, so a legitimate
    derivation is recorded rather than refused. Truncation lands in that case:
    the used digest differs from the stamp, which is how `data_provenance.csv`
    shows a fit saw fewer rows than the table. A frame that could not be such a
    derivation (more rows or more events than the stamped frame) is refused, and
    an unstamped frame returns None: that fit is unlabelled and `fit_source`
    says so, instead of borrowing a label from elsewhere.
    """
    fp = getattr(df, "attrs", {}).get("provenance")
    if not isinstance(fp, dict):
        return None
    used = frame_digest(df)
    if used == fp.get("frame_sha256"):
        return fp
    got = frame_stats(df)
    grew = [f"{key}: frame has {got[key]:,} but {fp.get('data_file')} has {fp[key]:,}"
            for key in ("n_rows", "hb_total", "crash_total")
            if fp.get(key) is not None and got.get(key) is not None
            and got[key] > fp[key]]
    if grew:
        raise ProvenanceError(
            "frame_provenance: frame is not a subset of its stamp — "
            + "; ".join(grew))
    out = dict(fp)
    out["frame_sha256_used"] = used
    return out


def attach(df_out, fp):
    """Copy the provenance columns into a table about to be written."""
    df_out = df_out.copy()
    if fp:
        df_out["prov_data_file"] = fp.get("data_file")
        df_out["prov_data_sha256"] = (fp.get("data_sha256") or "")[:12]
        df_out["prov_frame_sha256"] = (fp.get("frame_sha256") or "")[:12]
        df_out["prov_n_rows"] = fp.get("n_rows")
    return df_out


def fit_provenance_cols(fit):
    """Provenance of one fit, as columns for a per-fit (per-fold) row.

    `attach` labels a table once, which works when every row came from the same
    fit. A K-fold or leave-one-LGA-out table has one fit per row, each on its
    own training frame, so the evidence has to travel on the row: the parent
    stamp, the fold's own digest, and the rows it was fitted on. A fit with no
    stamp cannot be labelled at all: empty columns would land on the row as
    NaN, indistinguishable from a provenance nobody checked, so it raises
    rather than writing a row that merely looks unlabelled.
    """
    fp = (fit or {}).get("provenance")
    if not isinstance(fp, dict):
        raise ProvenanceError(
            f"{(fit or {}).get('label') or 'fit'}: no provenance stamp on the "
            f"fit, so its row cannot be labelled")
    cols = {"prov_data_file": fp.get("data_file"),
            "prov_data_sha256": (fp.get("data_sha256") or "")[:12],
            "prov_frame_sha256": (fp.get("frame_sha256") or "")[:12],
            "prov_frame_sha256_used": (fp.get("frame_sha256_used") or "")[:12]}
    if fit.get("n") is not None:
        cols["prov_train_rows"] = int(fit["n"])
    return cols


def record(out_dir, artifact, fp, extra=None):
    """Append/replace this artefact's row in `data_provenance.csv`."""
    if fp is None:
        raise ProvenanceError(f"{artifact}: no provenance to record")
    path = os.path.join(out_dir, "data_provenance.csv")
    row = {"artifact": artifact, **{k: fp.get(k) for k in (
        "data_file", "data_path", "data_sha256", "data_bytes", "data_mtime",
        "frame_sha256", "frame_sha256_used",
        "n_rows", "hb_total", "crash_total")},
        "mcr_version": MP.engine_version(),
        "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        row.update({k: v for k, v in extra.items() if k != "artifact"})
    rows = []
    if os.path.exists(path):
        try:
            old = pd.read_csv(path)
            if "artifact" in old.columns:
                rows = old[old["artifact"] != artifact].to_dict("records")
        except Exception:
            rows = []
    rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)
    MP.write_receipt(os.path.join(out_dir, artifact),
                     "hb_search/provenance.record", require=True)
    return path


# --------------------------------------------------------------------------
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 0
    if argv[0] == "--verify":
        table = pd.read_csv(argv[1])
        bad = 0
        for _, r in table.iterrows():
            now = sha256_of(str(r["data_path"]))
            ok = now is not None and now == str(r["data_sha256"])
            print(f"  [{'OK ' if ok else 'BAD'}] {r['artifact']:<32s} "
                  f"{r['data_file']}")
            bad += 0 if ok else 1
        print(f"\n  {len(table) - bad}/{len(table)} artefacts match their "
              f"recorded data file")
        return 0 if bad == 0 else 1
    for p in argv:
        df = pd.read_csv(p, low_memory=False)
        print(describe(fingerprint(p, df)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
