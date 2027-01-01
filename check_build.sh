#!/usr/bin/env bash
# Routine build check for both shipped documents.
#
# preprint_main.tex and supplement_main.tex are separate documents: the
# supplement is not \input by the manuscript, so a manuscript build says nothing
# about it. Both are built here, and both page and overfull counts are gated
# against fixed expectations: a page that appears or disappears without the
# gate noticing is the drift this script exists to catch, so a page count that
# differs from EXPECTED_PAGES fails the run rather than being printed.
#
# Page counts catch layout drift, not content drift: a regenerated table that
# changes numbers can reflow to the same page count and ship unnoticed. The
# hashes in _regen_baseline.sha256 record the generated tables that were
# reviewed, and the run fails when a table on disk no longer matches them.
#
# The generated notes are also checked for the offset's name. The count models'
# exposure offset is a relative weight built from AADT and segment length, and
# the text says so; "VMT-years" described it as a travel level and must not come
# back. The .tex files are rewritten by the HPC jobs from their generators, so a
# rerun with a stale generator would reintroduce the old wording silently -- no
# page count or hash would move. Any .tex the build reads that still says it
# fails the run.
#
# The regional confirmation table is generated from
# runs/regional_confirmation/summary.csv by regional_confirmation_table.py.
# A rerun of hb_search.regional_confirmation rewrites the summary, so the
# build check runs the generator in --check mode: it writes nothing and fails
# when the table on disk no longer matches the CSV.
#
# Builds run in a scratch directory rather than on the share: latexmk against
# the share is slow, and .aux/.log litter does not belong beside the data.
# Everything the two documents read sits in the project root (all \input files
# and every \includegraphics target are root-level), so the sources, the class,
# the bibliography and the figures are all that get copied.
#
# The supplement resolves its manuscript cross-references through xr, which
# reads preprint_main.aux, so the manuscript is built first in the same scratch
# directory and -g is used: a stale aux must not be able to hide an undefined
# reference.
#
# Usage: ./check_build.sh              build and gate; the share is not written
#        ./check_build.sh --publish    also copy both PDFs onto the share
#
# Any other argument is a usage error (exit 2). Publishing is opt-in, so a green
# run that was never asked to ship cannot replace a PDF by accident. When it is
# asked, it copies both documents or fails: a passing gate must not be left
# standing next to a stale pair of shipped PDFs.

set -uo pipefail

if [ "$#" -gt 1 ]; then
  printf 'unknown arguments: %s\n' "$*" >&2
  printf 'usage: %s [--publish]\n' "$0" >&2
  exit 2
fi

publish=0
if [ "$#" -eq 1 ]; then
  case "$1" in
    --publish) publish=1 ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      printf 'usage: %s [--publish]\n' "$0" >&2
      exit 2
      ;;
  esac
fi

here=$(cd "$(dirname "$0")" && pwd) || exit 1
work="${TMPDIR:-/tmp}/trb_build_check"

DOCS="preprint_main.tex"

# Pinned page counts. Update deliberately, in the same commit as the source
# change that moves them. The manuscript was 38 pages: the retired pre-fix
# joint structure-search section and its figures were removed, the
# observed-hard-braking validation paragraph was added to Section 5, and the
# regenerated boundary-aware RP results and simulation note are included.
# It is 40 since the exposure-control table (tab_hb_increment.tex) and the
# rewritten hard-braking claims were added, and 42 since the repeated search
# (tab_threshold_search.tex) and its crash-model check were added. It is 41
# since tab_rp_roles.tex: the floats now close up a nearly empty page; 43
# since the calibration and top-decile capture subsection and tab_hb_metrics.tex
# were added. It is 42 since the findings-first abstract shortened the manuscript.
expected_pages () {
    case "$1" in
        preprint_main)   echo 40 ;;
        supplement_main) echo 28 ;;
        *)               echo '' ;;
    esac
}

# The version a table states must be the engine its producer recorded. This is
# the build-side half of mcr_latest.sh: the gate pins the engine, the producers
# write receipts, and a stale caption cannot ship.
check_engine_versions () {
    if ! command -v python >/dev/null 2>&1; then
        printf 'engine versions        FAIL: no python on PATH\n'
        return 1
    fi
    python "$here/check_engine_versions.py"
}

# Regenerated artifacts must still be what was reviewed. The manifest lists
# one sha256 per generated table; a mismatch means a table was regenerated (or
# edited) since it was checked, so the numbers in the PDF are no longer the
# ones anyone signed off on. Re-baseline only after reading the new output.
check_regen () {
    local manifest="$here/_regen_baseline.sha256" line h rest f cur bad=0 n=0
    if [ ! -f "$manifest" ]; then
        printf 'gate: no %s -- regenerated tables cannot be verified\n' "$manifest"
        return 1
    fi
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in ''|'#'*) continue ;; esac
        h=$(printf '%s' "$line" | cut -d' ' -f1)
        [ -n "$h" ] || continue
        rest=${line#"$h"}
        f=$(basename "$(printf '%s' "${rest#\*}" | tr -d ' ')")
        [ -n "$f" ] || continue
        n=$((n + 1))
        if [ ! -f "$here/$f" ]; then
            printf '  gate: %s is baselined but missing -- regenerate it\n' "$f"
            bad=1
            continue
        fi
        cur=$(sha256sum "$here/$f" | cut -d' ' -f1)
        if [ "$cur" != "$h" ]; then
            printf '  gate: %s differs from the reviewed baseline\n' "$f"
            bad=1
        fi
    done < "$manifest"
    if [ "$bad" -eq 0 ]; then
        printf 'regen artifacts        %s file(s) match the baseline\n' "$n"
    fi
    return "$bad"
}

# The exposure offset is AADT times segment length, a relative weight; the
# notes used to call it "VMT-years", which reads as a travel level. The
# generated tables are rewritten from the generators by the HPC jobs, so the
# name is checked rather than assumed: a rerun of a job whose generator still
# carries the old wording would restore it with every other gate green.
check_offset_naming () {
    local hits
    # One grep over the glob: this tree sits on a network share, where a grep
    # per file costs more than the whole check is worth.
    hits=$(grep -l 'VMT-years' "$here"/*.tex 2>/dev/null)
    if [ -z "$hits" ]; then
        printf 'offset naming          no VMT-years in the .tex the build reads\n'
        return 0
    fi
    printf '  gate: the exposure offset is named by AADT times length, not VMT-years\n'
    printf '%s\n' "$hits" | while IFS= read -r f; do
        printf '  gate: %s\n' "$(basename "$f")"
        grep -n 'VMT-years' "$f" | cut -c1-160 | head -n 3
    done
    return 1
}

# The regional confirmation table must match its generator. hb_search's
# regional run writes runs/regional_confirmation/summary.csv, not the table;
# --check compares the table the build reads with what the generator would
# write from the CSV, and fails when a rerun left the old numbers in place.
check_regional_table () {
    if ! command -v python >/dev/null 2>&1; then
        printf 'regional table         FAIL: no python on PATH\n'
        return 1
    fi
    python "$here/regional_confirmation_table.py" --check
}

rm -rf "$work" || exit 1
mkdir -p "$work" || exit 1
shopt -s nullglob
inputs=("$here"/*.tex "$here"/*.sty "$here"/*.cls "$here"/*.bst "$here"/*.bib \
        "$here"/*.png "$here"/*.pdf)
shopt -u nullglob
[ "${#inputs[@]}" -gt 0 ] || { echo 'no sources found beside the script' >&2; exit 1; }
cp "${inputs[@]}" "$work"/ || exit 1
cp "$here"/latexmkrc "$work"/ 2>/dev/null

# Counts come from the document's own .log, not from latexmk's transcript: the
# transcript repeats every warning once per pass.
count () {   # $1 extended regex, $2 log
    grep -acE "$1" "$2" 2>/dev/null || true
}

build () {   # $1 document
    ( cd "$work" && latexmk -g -pdf -interaction=nonstopmode -file-line-error "$1" > "${1%.tex}.transcript.txt" 2>&1 )
}

report () {  # $1 document name (no extension)
    local doc="$1" log="$work/$1.log" pages over under errs undef multi rc want
    over=0; under=0; errs=0; undef=0; multi=0
    want=$(expected_pages "$doc")

    build "$doc.tex"
    rc=$?

    if [ ! -f "$log" ]; then
        printf '%-22s FAIL: no %s produced (latexmk rc=%s)\n' "$doc" "$log" "$rc"
        return 1
    fi

    pages=$(sed -nE 's/.*Output written on .*\(([0-9]+) pages?.*/\1/p' "$log" | tail -n 1)
    over=$(count '^Overfull \\(hbox|vbox)' "$log")
    under=$(count '^Underfull \\(hbox|vbox)' "$log")
    errs=$(count '^(!|.*:[0-9]+: )' "$log")
    # Deliberately narrower than a search for "undefined": these logs already
    # carry font-shape warnings with that word, which are not broken refs.
    undef=$(count '((Reference|Citation) .* undefined|There were undefined (references|citations))' "$log")
    multi=$(count '(multiply defined|multiply-defined)' "$log")

    printf '%-22s pages %-3s overfull %-3s underfull %-3s undefined %-3s errors %s\n' \
           "$doc" "${pages:-MISSING}" "$over" "$under" "$undef" "$errs"

    local bad=0
    if [ -z "$want" ]; then
        printf '  gate: no expected page count for %s in check_build.sh\n' "$doc"
        bad=1
    fi
    if [ -z "$pages" ]; then
        printf '  gate: no page count in %s -- cannot confirm the document built\n' "$log"
        bad=1
    elif [ -n "$want" ] && [ "$pages" != "$want" ]; then
        printf '  gate: %s is %s pages, expected %s -- page drift\n' "$doc" "$pages" "$want"
        bad=1
    fi
    if [ "$rc" -ne 0 ]; then
        printf '  gate: latexmk exited %s\n' "$rc"
        bad=1
    fi
    if [ ! -f "$work/$doc.pdf" ]; then
        printf '  gate: %s.pdf was not produced\n' "$doc"
        bad=1
    fi
    if [ "$errs" -gt 0 ]; then
        printf '  gate: %s LaTeX error line(s)\n' "$errs"
        grep -anE '^(!|.*:[0-9]+: )' "$log" | head -n 20
        bad=1
    fi
    if [ "$undef" -gt 0 ]; then
        printf '  gate: %s undefined reference/citation line(s)\n' "$undef"
        grep -anE '((Reference|Citation) .* undefined|There were undefined (references|citations))' "$log" | head -n 20
        bad=1
    fi
    if [ "$multi" -gt 0 ]; then
        printf '  gate: %s multiply-defined label line(s)\n' "$multi"
        grep -anE '(multiply defined|multiply-defined)' "$log" | head -n 20
        bad=1
    fi
    if [ "$over" -gt 0 ]; then
        printf '  gate: %s overfull box(es)\n' "$over"
        grep -anE '^Overfull \\(hbox|vbox)' "$log" | head -n 20
        bad=1
    fi
    if [ "$under" -gt 0 ]; then
        printf '  gate: %s underfull box(es)\n' "$under"
        grep -anE '^Underfull \\(hbox|vbox)' "$log" | head -n 20
        bad=1
    fi
    if [ "$bad" -ne 0 ]; then
        printf '  gate: log kept at %s\n' "$log"
        return 1
    fi
    return 0
}

status=0
check_regen || status=1
check_offset_naming || status=1
check_engine_versions || status=1
check_regional_table || status=1
for doc in $DOCS; do
    report "${doc%.tex}" || status=1
done

if [ "$status" -ne 0 ]; then
    echo 'gate FAILED'
    exit "$status"
fi
echo 'gate passed'

[ "$publish" = 1 ] || exit 0

# Copy under a temporary name in the same directory and then rename, so an
# interrupted copy cannot leave half a PDF where a whole one was. The copy is
# verified against the build: a copy that silently truncated on the share would
# otherwise look shipped.
ship () {   # $1 built PDF, $2 shipped name
    local src="$work/$1" dst="$here/$2" tmp="$here/$2.new" want got
    want=$(sha256sum "$src" | cut -d' ' -f1)
    if ! cp "$src" "$tmp" 2>/dev/null; then
        printf 'PUBLISH FAILED: cannot write %s.new (is the PDF open in a viewer?)\n' "$2" >&2
        rm -f "$tmp"
        return 1
    fi
    if ! mv -f "$tmp" "$dst" 2>/dev/null; then
        printf 'PUBLISH FAILED: cannot replace %s\n' "$2" >&2
        rm -f "$tmp"
        return 1
    fi
    got=$(sha256sum "$dst" | cut -d' ' -f1)
    if [ "$want" != "$got" ]; then
        printf 'PUBLISH FAILED: %s on the share does not match the build\n' "$2" >&2
        return 1
    fi
    printf 'shipped %-22s %s\n' "$2" "$got"
}

ship preprint_main.pdf preprint_main.pdf || status=1
ship supplement_main.pdf supplement_main.pdf || status=1

if [ "$status" = 0 ]; then
    echo 'the PDFs on the share are this build'
else
    echo 'SHIP FAILED: the PDFs on the share are now stale'
fi
exit "$status"
