"""Temporary test harness for check_engine_versions.py and mcr_provenance.py."""
import importlib.util
import json
import os
import tempfile
import time


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def table(root, name, claim, version=None, source=None, extra=""):
    write(os.path.join(root, "preprint_main.tex"), f"\\input{{{name}}}\n")
    write(os.path.join(root, "supplement_main.tex"), "")
    claim_tex = (f"\\caption{{Engine metacountregressor {claim}}}\n"
                 if claim else "\\caption{No engine named}\n")
    write(os.path.join(root, name), claim_tex + extra)
    if version is not None:
        write(os.path.join(root, name + ".mcr.json"),
              json.dumps({"artifact": name, "producer": "test",
                          "mcr_version": version}))
    if source:
        write(os.path.join(root, source), "x\n")


def run(mod, root):
    mod.HERE = root
    return mod.main()


def main():
    here = os.path.dirname(os.path.abspath("check_engine_versions.py"))
    src = os.path.join(here, "check_engine_versions.py")
    tmp = tempfile.mkdtemp(prefix="engine_gate_")
    n = 0

    def case(tag, expect, claim, version, **kw):
        nonlocal n
        n += 1
        root = os.path.join(tmp, tag)
        os.makedirs(root)
        table(root, "tab.tex", claim, version, **kw)
        got = run(load(f"m{n}", src), root)
        assert got == expect, f"{tag}: expected {expect}, got {got}"
        print(f"  {tag}: {'pass' if expect == 0 else 'fail'}")

    case("match", 0, "1.0.227", "1.0.227")
    case("mismatch", 1, "1.0.154", "1.0.227")
    case("missing-receipt", 1, "1.0.154", None)
    case("wrapped-claim", 1, "1.0.154", "1.0.227",
         extra="metacountregressor\n1.0.154\n")
    case("two-versions", 1, "1.0.227", "1.0.227",
         extra="metacountregressor 1.0.154\n")
    case("no-claim", 0, None, None)

    root = os.path.join(tmp, "source-newer")
    os.makedirs(root)
    table(root, "tab.tex", "1.0.154", "1.0.154", source="src.csv")
    mod = load("source", src)
    mod.SOURCES = {"tab.tex": ["src.csv"]}
    src_path = os.path.join(root, "src.csv")
    future = time.time() + 600
    os.utime(src_path, (future, future))
    assert run(mod, root) == 1
    print("  source-newer: fail")

    root = os.path.join(tmp, "source-receipt")
    os.makedirs(root)
    table(root, "tab.tex", "1.0.154", "1.0.154", source="src.csv")
    mod = load("source_receipt", src)
    mod.SOURCES = {"tab.tex": ["src.csv"]}
    write(os.path.join(root, "src.csv.mcr.json"),
          json.dumps({"artifact": "src.csv", "producer": "rerun",
                      "mcr_version": "1.0.227"}))
    assert run(mod, root) == 1
    print("  source-receipt: fail")

    root = os.path.join(tmp, "copied-receipt")
    os.makedirs(root)
    table(root, "tab.tex", "1.0.227", "1.0.227")
    rec = os.path.join(root, "tab.tex.mcr.json")
    data = json.load(open(rec, encoding="utf-8"))
    data["artifact"] = "other.tex"
    write(rec, json.dumps(data))
    assert run(load("copied", src), root) == 1
    print("  copied-receipt: fail")

    root = os.path.join(tmp, "receipt")
    os.makedirs(root)
    tex = os.path.join(root, "tab.tex")
    write(tex, "x\n")
    mp = load("mp", os.path.join(here, "mcr_provenance.py"))
    rec = mp.stamp_tex(tex, "harness")
    assert rec["mcr_version"] and os.path.isfile(tex + ".mcr.json")
    assert mp.stamp_tex(os.path.join(root, "absent.tex"), "harness") is None
    assert not os.path.exists(os.path.join(root, "absent.tex.mcr.json"))
    print(f"  stamp: {rec['mcr_version']}, missing table gets no receipt")
    print("PASSED engine gate harness")


if __name__ == "__main__":
    main()
