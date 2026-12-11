# shellcheck shell=bash
# mcr_latest.sh -- put every model run on the LATEST metacountregressor on PyPI.
#
# Sourced, never executed:
#     source "$PROJ_DIR/mcr_latest.sh" || exit 1
#     source "$PROJ_DIR/mcr_latest.sh" bayesian || exit 1   # + [bayesian] extra
#
# Why this exists: `pip install --upgrade ... | tail -5` was piped, the conda
# env is shared, and the PBS files run without `set -e`. A failed or racing
# install therefore left jobs running on a stale wheel -- jobs 25258209 and
# 25271015 fitted everything on 1.0.143, and job 25277158 ran on after its own
# version assert had already fired. A minimum-version assert cannot catch that
# class of bug once the floor is old, so this compares the installed wheel with
# the version PyPI advertises at run time and fails the job on any difference.
#
# It (1) upgrades under a cross-job flock on the shared env, (2) reads the
# INSTALLED version from distribution metadata rather than m.__version__ (the
# 1.0.151 wheel ships a stale in-code "1.0.143" string while dist-info is
# correct), and (3) refuses to continue unless installed == PyPI latest.
#
# Exported so the PBS job log records the engine actually used (and so a writer
# could stamp it into the numbers it produces):
#   MCR_VERSION        installed version actually used
#   MCR_PYPI_LATEST    version PyPI advertised at check time ("pinned" if pinned)
#   MCR_PIP_SPEC       exact pip requirement installed
#   MCR_VERIFIED_AT    UTC timestamp of the check
#
# Knobs, all off by default:
#   MCR_EXTRA=bayesian        pip extra to install (validated against the
#                             wheel's Provides-Extra; unknown extras abort)
#   MCR_PYTHON=python3        interpreter to install into (default: first of
#                             `python`, `python3` on PATH)
#   MCR_ALLOW_PIN=1.0.189     deliberate single-engine pin: install exactly this
#                             version and skip the PyPI comparison. Only
#                             run_gse_rp_pilot_abd.pbs uses it, because its
#                             sibling arm C (job 26839180) was produced on
#                             1.0.189 and mixing engines inside one table would
#                             silently invalidate the comparison.
#   MCR_ALLOW_UNVERIFIED=1    continue when PyPI cannot be reached AND the
#                             installed wheel is older than the validated floor.
#                             For offline nodes only; never for a reported run.
#   MCR_MIN_VERIFIED=x.y.z    floor used when PyPI is unreachable (default below).

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "mcr_latest.sh must be sourced, not executed: source mcr_latest.sh" >&2
    exit 2
fi

_mcr_extra="${MCR_EXTRA:-}"
_mcr_floor="${MCR_MIN_VERIFIED:-1.0.226}"
_mcr_py="${MCR_PYTHON:-}"
if [ -z "$_mcr_py" ]; then
    if command -v python >/dev/null 2>&1; then
        _mcr_py=python
    elif command -v python3 >/dev/null 2>&1; then
        _mcr_py=python3
    fi
fi
if [ -z "$_mcr_py" ]; then
    echo "mcr_latest: FATAL: no python interpreter on PATH (set MCR_PYTHON)" >&2
    return 1
fi

if [ -n "${MCR_ALLOW_PIN:-}" ]; then
    _mcr_spec="metacountregressor==${MCR_ALLOW_PIN}"
else
    _mcr_spec="metacountregressor"
    [ -n "$_mcr_extra" ] && _mcr_spec="metacountregressor[${_mcr_extra}]"
fi

# Serialize installs into the shared conda env; fall back to a node-local lock
# dir if the shared tree is not writable from this node.
_mcr_lock_dir="/mnt/hpccs01/home/ahernz/test_runs_tours/code"
if ! mkdir -p "$_mcr_lock_dir" 2>/dev/null || [ ! -w "$_mcr_lock_dir" ]; then
    _mcr_lock_dir="${TMPDIR:-/tmp}"
    echo "mcr_latest: shared lock dir unavailable; locking under $_mcr_lock_dir" >&2
fi

echo "mcr_latest: installing $_mcr_spec from PyPI ..."
(
    flock -w 1800 9 2>/dev/null || echo "mcr_latest: flock unavailable, proceeding without lock" >&2
    "$_mcr_py" -m pip install --quiet --upgrade --retries 5 --timeout 60 "$_mcr_spec"
) 9>"$_mcr_lock_dir/.pkg_upgrade.lock"
_mcr_rc=$?
if [ "$_mcr_rc" -ne 0 ]; then
    if [ -n "${MCR_ALLOW_UNVERIFIED:-}" ]; then
        echo "mcr_latest: WARNING: pip install $_mcr_spec failed (rc=$_mcr_rc);" \
             "continuing to the version check only because MCR_ALLOW_UNVERIFIED=1" >&2
    else
        echo "mcr_latest: FATAL: pip install $_mcr_spec failed (rc=$_mcr_rc);" \
             "refusing to fit a model on an unverified wheel. Set" \
             "MCR_ALLOW_UNVERIFIED=1 only on a node with no package index." >&2
        unset _mcr_extra _mcr_floor _mcr_py _mcr_spec _mcr_lock_dir _mcr_rc
        return 1
    fi
fi

# One probe decides the verdict, so the version that is compared is the same
# one that was just installed.
_mcr_report="$("$_mcr_py" -c '
import json, sys, urllib.request
from importlib.metadata import metadata, version as dist_version

pin, floor, extra = sys.argv[1], sys.argv[2], sys.argv[3]

def key(text):
    parts = []
    for piece in str(text).split("+")[0].split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)

try:
    installed = dist_version("metacountregressor")
except Exception:
    print("MISSING - -")
    sys.exit(0)

if extra:
    try:
        _provide = metadata("metacountregressor").get_all("Provides-Extra") or []
    except Exception:
        _provide = []
    if extra not in _provide:
        print("BAD-EXTRA %s %s" % (installed, extra))
        sys.exit(0)

if pin:
    state = "PINNED" if key(installed) == key(pin) else "PIN-MISMATCH"
    print(state, installed, pin)
    sys.exit(0)

try:
    with urllib.request.urlopen("https://pypi.org/pypi/metacountregressor/json", timeout=45) as fh:
        latest = json.load(fh)["info"]["version"]
except Exception as exc:
    if key(installed) >= key(floor):
        print("UNVERIFIED-OK", installed, floor)
    else:
        print("UNVERIFIED-OLD", installed, floor)
    sys.exit(0)

if key(installed) == key(latest):
    print("LATEST", installed, latest)
else:
    print("STALE", installed, latest)
' "${MCR_ALLOW_PIN:-}" "$_mcr_floor" "${_mcr_extra:-}" 2>/dev/null)"

_mcr_state="${_mcr_report%% *}"
_mcr_rest="${_mcr_report#* }"
_mcr_inst="${_mcr_rest%% *}"
_mcr_third="${_mcr_rest#* }"
export MCR_VERIFIED_AT
MCR_VERIFIED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
export MCR_PIP_SPEC="$_mcr_spec"

case "$_mcr_state" in
    LATEST)
        export MCR_VERSION="$_mcr_inst"
        export MCR_PYPI_LATEST="$_mcr_third"
        echo "mcr_latest: metacountregressor ${MCR_VERSION} == PyPI latest (${MCR_PIP_SPEC})"
        _mcr_ok=0
        ;;
    PINNED)
        export MCR_VERSION="$_mcr_inst"
        export MCR_PYPI_LATEST="pinned"
        echo "mcr_latest: WARNING: deliberate single-engine pin ${MCR_VERSION};" \
             "NOT the PyPI latest -- results are only comparable within this engine" >&2
        _mcr_ok=0
        ;;
    STALE)
        echo "mcr_latest: FATAL: installed ${_mcr_inst}, PyPI latest ${_mcr_third}." \
             "pip upgraded from a stale index (or the install did not take);" \
             "refusing to fit a model on a stale wheel." >&2
        _mcr_ok=1
        ;;
    UNVERIFIED-OK)
        export MCR_VERSION="$_mcr_inst"
        export MCR_PYPI_LATEST="unreachable"
        echo "mcr_latest: WARNING: pypi.org unreachable; installed ${MCR_VERSION} is at or" \
             "above the validated floor ${_mcr_third}, continuing WITHOUT confirming latest" >&2
        _mcr_ok=0
        ;;
    UNVERIFIED-OLD)
        if [ -n "${MCR_ALLOW_UNVERIFIED:-}" ]; then
            export MCR_VERSION="$_mcr_inst"
            export MCR_PYPI_LATEST="unverified"
            echo "mcr_latest: WARNING: pypi.org unreachable and ${MCR_VERSION} <" \
                 "${_mcr_third}; continuing only because MCR_ALLOW_UNVERIFIED=1" >&2
            _mcr_ok=0
        else
            echo "mcr_latest: FATAL: pypi.org unreachable and installed ${_mcr_inst} is below" \
                 "the validated floor ${_mcr_third}. Retry the node, or set" \
                 "MCR_ALLOW_UNVERIFIED=1 to accept an unverified engine." >&2
            _mcr_ok=1
        fi
        ;;
    BAD-EXTRA)
        echo "mcr_latest: FATAL: metacountregressor ${_mcr_inst} does not provide" \
             "extra '${_mcr_third}'; check MCR_EXTRA" >&2
        _mcr_ok=1
        ;;
    PIN-MISMATCH)
        echo "mcr_latest: FATAL: pin ${_mcr_third} requested but installed ${_mcr_inst}" >&2
        _mcr_ok=1
        ;;
    MISSING)
        echo "mcr_latest: FATAL: metacountregressor is not installed after pip succeeded" >&2
        _mcr_ok=1
        ;;
    *)
        echo "mcr_latest: FATAL: could not read the installed version: ${_mcr_report}" >&2
        _mcr_ok=1
        ;;
esac

# The [bayesian] extra is useless without pymc; check it when it was requested.
if [ "$_mcr_ok" -eq 0 ] && [ "$_mcr_extra" = "bayesian" ]; then
    if ! "$_mcr_py" -c "import pymc" >/dev/null 2>&1; then
        echo "mcr_latest: FATAL: metacountregressor[bayesian] installed but pymc does not import" >&2
        _mcr_ok=1
    fi
fi

if [ "$_mcr_ok" -eq 0 ]; then
    echo "mcr_latest: version ${MCR_VERSION} | spec ${MCR_PIP_SPEC} | ${MCR_VERIFIED_AT}"
fi
_mcr_rc="$_mcr_ok"
unset _mcr_extra _mcr_floor _mcr_py _mcr_spec _mcr_lock_dir _mcr_report \
      _mcr_state _mcr_rest _mcr_inst _mcr_third _mcr_ok
return "$_mcr_rc"
