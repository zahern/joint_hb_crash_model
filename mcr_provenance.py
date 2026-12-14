"""Record the metacountregressor build behind a table.

mcr_latest.sh pins the engine and exports MCR_VERSION for the job log. This
module makes the pin travel with the numbers: a producer writes
``<table>.mcr.json`` beside every table it emits, and check_build.sh reads it
back through check_engine_versions.py.

Use from a producer::

    import mcr_provenance as MP
    ... write the table ...
    MP.stamp_tex(path, "script_name.py")

The version is read from distribution metadata, not ``m.__version__``: the
1.0.151 wheel shipped a stale in-code "1.0.143". If MCR_VERSION is exported by
the gate, a disagreement means this script is not running under the interpreter
the gate installed into. The receipt records what actually ran and warns,
because that is the attribution that matters.
"""
import json
import os
import platform
import socket
import sys
import time
from importlib.metadata import version as _dist_version


def engine_version():
    """Version of metacountregressor that this interpreter imports."""
    v = _dist_version("metacountregressor")
    gated = os.environ.get("MCR_VERSION")
    if gated and gated != v:
        print(f"mcr_provenance: WARNING: MCR_VERSION={gated} but this "
              f"interpreter has metacountregressor {v}; recording {v}",
              file=sys.stderr)
    return v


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
        "mcr_version": engine_version(),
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
