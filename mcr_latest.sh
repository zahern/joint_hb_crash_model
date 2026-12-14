# shellcheck shell=bash
# mcr_latest.sh -- put every model run on the PINNED metacountregressor.
#
# Sourced, never executed:
#     source "$PROJ_DIR/mcr_latest.sh" || exit 1
#
# Why this exists: `pip install --upgrade ... | tail -5` was piped, the conda
# env is shared, and the PBS files run without `set -e`. A failed or racing
# install therefore left jobs running on a stale wheel -- jobs 25258209 and
# 25271015 fitted everything on 1.0.143, and job 25277158 ran on after its own
# version assert had already fired. This gate installs one exact pin under a
# cross-job flock and reads the INSTALLED version back from distribution
# metadata, not m.__version__ (the 1.0.151 wheel ships a stale in-code
# "1.0.143"). Any difference from the pin stops the job.
#
# MCR_VERSION is exported for the producers: mcr_provenance.py writes it into
# <table>.mcr.json beside every table the job emits, and
# check_engine_versions.py fails the paper build when a table's stated version
# disagrees with that receipt.
#
# Knobs, all off by default:
#   MCR_EXTRA=bayesian        pip extra to install (validated against the
#                             wheel's Provides-Extra; unknown extras abort)
#   MCR_PYTHON=python3        interpreter to install into (default: first of
#                             `python`, `python3` on PATH)
#   MCR_ALLOW_PIN=1.0.189     install this version instead of the default pin.
#                             Only run_gse_rp_pilot_abd.pbs uses it: its sibling
#                             arm C (job 26839180) was produced on 1.0.189 and
#                             mixing engines inside one table would silently
#                             invalidate the comparison.
#   MCR_ALLOW_UNVERIFIED=1    continue when pip cannot install at all (offline
#                             node). Never for a reported run.

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "mcr_latest.sh must be sourced, not executed: source mcr_latest.sh" >&2
    exit 2
fi

_mcr_extra="${MCR_EXTRA:-}"
_mcr_pin="${MCR_ALLOW_PIN:-1.0.227}"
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

_mcr_spec="metacountregressor==${_mcr_pin}"
if [ -n "$_mcr_extra" ]; then
    _mcr_spec="metacountregressor[${_mcr_extra}]==${_mcr_pin}"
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

_mcr_ok=1
_mcr_why=""
if [ "$_mcr_rc" -ne 0 ]; then
    if [ -z "${MCR_ALLOW_UNVERIFIED:-}" ]; then
        _mcr_why="pip install $_mcr_spec failed (rc=$_mcr_rc); set MCR_ALLOW_UNVERIFIED=1 only on a node with no package index"
    else
        echo "mcr_latest: WARNING: pip install $_mcr_spec failed (rc=$_mcr_rc); continuing only because MCR_ALLOW_UNVERIFIED=1" >&2
    fi
fi

if [ -z "$_mcr_why" ]; then
    # One probe decides the verdict, and it prints the fields as shell
    # assignments so the caller never has to slice a report string.
    _mcr_report="$("$_mcr_py" -c '
import sys
from importlib.metadata import metadata, version

pin, extra = sys.argv[1], sys.argv[2]

def same(installed, wanted):
    try:
        from packaging.version import Version
        a, b = Version(installed), Version(wanted)
        if a.local is not None or b.local is not None:
            a, b = Version(a.public), Version(b.public)
        return a == b
    except Exception:
        return installed.split("+")[0] == wanted.split("+")[0]

try:
    installed = version("metacountregressor")
except Exception:
    print("_mcr_state=MISSING")
    print("_mcr_inst=")
    print("_mcr_third=" + pin)
    sys.exit(0)

if extra:
    try:
        have = metadata("metacountregressor").get_all("Provides-Extra") or []
    except Exception:
        have = []
    if extra not in have:
        print("_mcr_state=BAD-EXTRA")
        print("_mcr_inst=" + installed)
        print("_mcr_third=" + extra)
        sys.exit(0)

state = "PINNED" if same(installed, pin) else "PIN-MISMATCH"
print("_mcr_state=" + state)
print("_mcr_inst=" + installed)
print("_mcr_third=" + pin)
' "$_mcr_pin" "$_mcr_extra" 2>/dev/null)"

    _mcr_state=""
    _mcr_inst=""
    _mcr_third=""
    while IFS='=' read -r _mcr_key _mcr_val; do
        _mcr_val="${_mcr_val%$'\r'}"
        case "$_mcr_key" in
            _mcr_state) _mcr_state="$_mcr_val" ;;
            _mcr_inst)  _mcr_inst="$_mcr_val" ;;
            _mcr_third) _mcr_third="$_mcr_val" ;;
        esac
    done <<< "$_mcr_report"

    case "$_mcr_state" in
        PINNED)
            _mcr_ok=0
            ;;
        PIN-MISMATCH)
            _mcr_why="pin ${_mcr_pin} requested but installed ${_mcr_inst}"
            ;;
        BAD-EXTRA)
            _mcr_why="metacountregressor ${_mcr_inst} does not provide extra '${_mcr_extra}' (check MCR_EXTRA)"
            ;;
        MISSING)
            _mcr_why="metacountregressor is not installed after pip succeeded"
            ;;
        *)
            _mcr_why="could not read the installed version (probe said '${_mcr_state}')"
            ;;
    esac

    # The [bayesian] extra is useless without pymc.
    if [ "$_mcr_ok" -eq 0 ] && [ "$_mcr_extra" = "bayesian" ] \
       && ! "$_mcr_py" -c "import pymc" >/dev/null 2>&1; then
        _mcr_ok=1
        _mcr_why="metacountregressor[bayesian] installed but pymc does not import"
    fi
fi

if [ "$_mcr_ok" -eq 0 ]; then
    export MCR_VERSION="$_mcr_inst"
    echo "mcr_latest: metacountregressor ${MCR_VERSION} == pinned ${_mcr_pin}" \
         "(${_mcr_spec})"
else
    echo "mcr_latest: FATAL: ${_mcr_why}; refusing to fit a model on an" \
         "unverified wheel." >&2
fi

unset _mcr_extra _mcr_pin _mcr_py _mcr_spec _mcr_lock_dir _mcr_rc \
      _mcr_report _mcr_state _mcr_inst _mcr_third _mcr_why _mcr_key _mcr_val
return "$_mcr_ok"
