#!/usr/bin/env python3
"""Fail when a paper table claims an engine that did not produce it.

mcr_latest.sh pins the metacountregressor build and exports MCR_VERSION.
Producers write ``<table>.mcr.json`` beside each table (mcr_provenance.py).
This gate reads every engine version a table names and compares it with the
receipts.

It fails when:
  * a table claims a version but no receipt exists, so nobody recorded which
    engine produced its numbers;
  * a table names more than one version (one claim, or none);
  * the receipt disagrees with the claim, which is what a rerun on a new
    engine leaves behind when the prose was not updated;
  * a source file the table is built from is newer than the table, so the
    table still shows the old run's numbers;
  * the table itself was edited after its receipt.

Run by check_build.sh; exit 1 on any problem.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = ["preprint_main.tex", "supplement_main.tex"]
# A version within 160 characters after the package name, across line breaks:
# a wrapped caption must not hide a stale claim.
CLAIM = re.compile(r"metacountregressor(.{0,160}?)(\d+\.\d+\.\d+)",
                   re.S | re.I)
FRESH = 300  # seconds of mtime slack for files written in one pipeline step

# Tables built from files a run produces: the run's receipt is the engine
# evidence, and a newer source means the table is out of date.
SOURCES = {
    "eb_search_mcr_role.tex": ["eb_search_mcr_role_HB.csv",
                               "eb_search_mcr_role_Crash.csv"],
    "copula_identity.tex": ["copula_identity.csv"],
    "best_models_master.tex": ["best_models_master.csv"],
    "hb_specification_transfer.tex": ["spec_transfer.csv"],
    "hb_placebo_calibration.tex": ["placebo_fe_runs.csv",
                                    "placebo_searched_r25.csv",
                                    "placebo_searched_r500.csv"],
}


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def included():
    """The .tex files the two documents read, including nested \\input."""
    names = set(DOCS)
    queue = list(DOCS)
    while queue:
        doc = queue.pop()
        for m in re.finditer(r"\\input\{([^}]+)\}",
                             _read(os.path.join(HERE, doc))):
            name = m.group(1)
            if not name.endswith(".tex"):
                name += ".tex"
            if name not in names:
                names.add(name)
                queue.append(name)
    return sorted(names)


def receipt(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main():
    bad = []
    claims = 0
    own_receipts = 0
    backfilled = 0
    for name in included():
        path = os.path.join(HERE, name)
        if not os.path.isfile(path):
            continue

        # Source staleness applies to every included table, claim or not.
        sources = []
        newest = os.path.getmtime(path)
        for src in SOURCES.get(name, []):
            src_path = os.path.join(HERE, src)
            if not os.path.isfile(src_path):
                continue
            src_rec = receipt(src_path + ".mcr.json")
            if src_rec is not None:
                sources.append((f"{src}.mcr.json", src_rec))
            src_mtime = os.path.getmtime(src_path)
            if src_rec is None and src_mtime > newest + FRESH:
                bad.append(
                    f"{name}: {src} is newer than the table -- the run "
                    f"produced new numbers and the table was not refreshed")
            newest = max(newest, src_mtime)

        versions = sorted({m.group(2) for m in CLAIM.finditer(_read(path))})
        if not versions:
            continue
        claims += 1
        if len(versions) > 1:
            bad.append(
                f"{name}: names more than one engine version "
                f"({', '.join(versions)}) -- keep the version that produced "
                f"the table")
            continue
        claim = versions[0]

        evidence = []
        own = receipt(path + ".mcr.json")
        if own is not None:
            own_receipts += 1
            if own.get("backfill"):
                backfilled += 1
            if own.get("artifact") not in (None, name):
                bad.append(
                    f"{name}.mcr.json belongs to {own.get('artifact')} -- "
                    f"the receipt was copied from another table")
            evidence.append((f"{name}.mcr.json", own))
            edited = os.path.getmtime(path) - os.path.getmtime(
                path + ".mcr.json")
            if edited > FRESH:
                bad.append(
                    f"{name}: edited {int(edited / 60)} min after its engine "
                    f"receipt -- the table no longer matches the recorded run")
        evidence.extend(sources)

        if not evidence:
            bad.append(
                f"{name}: claims metacountregressor {claim} but no engine "
                f"receipt exists -- rerun its producer, or record the run in "
                f"{name}.mcr.json")
            continue
        for label, rec in evidence:
            got = str(rec.get("mcr_version", "?"))
            if got != claim:
                producer = rec.get("producer") or "unknown producer"
                bad.append(
                    f"{name}: says {claim}, but {label} says {got} "
                    f"({producer}) -- update the claim or rerun")

    if bad:
        for line in bad:
            print(f"  gate: {line}")
        print("  gate: engine versions do not match the tables' receipts")
        return 1
    if claims == 0:
        print("engine versions        no table states a metacountregressor "
              "version")
    else:
        if backfilled == own_receipts:
            how = f"{own_receipts} backfilled, rerun to replace"
        elif backfilled:
            how = (f"{own_receipts - backfilled} machine-recorded, "
                   f"{backfilled} backfilled")
        else:
            how = f"{own_receipts} machine-recorded"
        print(f"engine versions        {claims} claim(s) agree with their "
              f"receipts ({how})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
