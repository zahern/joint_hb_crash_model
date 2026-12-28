"""Record the metacountregressor build behind a table.

mcr_latest.sh pins the engine and exports MCR_VERSION for the job log. This
module makes the pin travel with the numbers: a producer writes
``<table>.mcr.json`` beside every table it emits, and check_build.sh reads it
back through check_engine_versions.py.

Use from a producer::

    import mcr_provenance as MP
    ... write the table ...
    MP.stamp_tex(path, "script_name.py")

A local checkout can shadow the wheel: _metacount_source.activate() puts one
first on sys.path, and the distribution metadata then names a version that did
not run. The receipt therefore records which code the import resolves to
(``mcr_source``) and that code's own version.

For a wheel the version is read from distribution metadata, not ``m.__version__``: the
1.0.151 wheel shipped a stale in-code "1.0.143". If MCR_VERSION is exported by
the gate, a disagreement means this script is not running under the interpreter
the gate installed into. The receipt records what actually ran and warns,
because that is the attribution that matters.
"""
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
import time
from importlib.metadata import distribution
from pathlib import Path


def _git_state(folder):
    """'<short commit>' or '<short commit>-dirty', or '' outside git."""
    def git(*args):
        return subprocess.run(["git", "-C", str(folder), *args],
                              capture_output=True, text=True, timeout=30)
    try:
        head = git("rev-parse", "--short", "HEAD")
        if head.returncode:
            return ""
        dirty = git("status", "--porcelain", "--untracked-files=no",
                    "--", "metacountregressor").stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return head.stdout.strip() + ("-dirty" if dirty else "")


def engine_source(origin, dist_version, site):
    """Describe the code at ``origin``: the installed wheel or a checkout."""
    root = Path(origin).resolve().parent.parent
    if root == Path(site).resolve():
        return {"mcr_source": "wheel", "mcr_version": dist_version}
    version_file = root / "version.txt"
    version = (version_file.read_text(encoding="utf-8").strip()
               if version_file.is_file() else "")
    commit = _git_state(root)
    return {"mcr_source": f"checkout {commit}".strip(),
            "mcr_version": version or "unknown"}


def engine():
    """Source and version of the metacountregressor this interpreter imports."""
    origin = importlib.util.find_spec("metacountregressor").origin
    # A checkout's egg-info can answer first, so look the wheel up by location.
    dist = distribution("metacountregressor")
    site = str(dist.locate_file(""))
    if (Path(site) / "version.txt").is_file():
        site = ""  # metadata came from a checkout, not from site-packages
    rec = engine_source(origin, dist.version, site or os.devnull)
    gated = os.environ.get("MCR_VERSION")
    if gated and gated != rec["mcr_version"]:
        print(f"mcr_provenance: WARNING: MCR_VERSION={gated} but this "
              f"interpreter runs {rec['mcr_version']} ({rec['mcr_source']}); "
              f"recording what runs", file=sys.stderr)
    return rec


def engine_version():
    """Version of metacountregressor that this interpreter imports."""
    return engine()["mcr_version"]


def write_receipt(artifact, producer, require=False):
    """Write ``<artifact>.mcr.json`` and return the record.

    ``require`` raises when the artifact is absent. The default only warns:
    a receipt for a table that was never written is inert, while a receipt
    written before its table is a millisecond early, not wrong.
    """
    path = os.path.abspath(str(artifact))
    if require and not os.path.isfile(path):
        raise FileNotFoundError(
            f"mcr_provenance: {path} does not exist -- write the table first")
    rec = {
        "artifact": os.path.basename(path),
        "producer": producer,
        **engine(),
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "host": socket.gethostname(),
        "job": os.environ.get("PBS_JOBID", ""),
    }
    out = path + ".mcr.json"
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
        f.write("\n")
    os.replace(tmp, out)
    return rec


def stamp_tex(path, producer):
    """Record the engine beside a table that the producer just wrote.

    No table means no receipt: a receipt without its numbers could later be
    mistaken for evidence that this engine produced a table it never wrote.
    """
    if not os.path.isfile(str(path)):
        print(f"mcr_provenance: WARNING: {path} is missing; no engine "
              f"receipt written for {producer}", file=sys.stderr)
        return None
    return write_receipt(path, producer)


if __name__ == "__main__":
    print(engine_version())
