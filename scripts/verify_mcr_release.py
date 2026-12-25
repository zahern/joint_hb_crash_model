"""Fail-closed check of the installed MetaCountRegressor release.

Run inside an isolated environment, at the start and at the end of a job. The
script installs nothing. It passes only when

  * the installed distribution version equals the expected one, which is
    --expected (offline nodes) or else the latest release on the index;
  * importing metacountregressor would load that distribution, not a source
    checkout earlier on the path;
  * with --wheel: the wheel's SHA-256 equals the published digest (or
    --expected-sha256) and every installed file still matches that wheel;
  * with --same-as: the version and wheel are those of an earlier receipt.

PASS_VERSION_ONLY says nothing about the wheel, and neither PASS status says
that the random-parameter API works: run hb_search.test_hb_proxy_rp_contract
for that.
"""
import argparse
import base64
import csv
import hashlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

PACKAGE = 'metacountregressor'
DEFAULT_INDEX = 'https://pypi.org'


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch_release(index):
    """Return (latest version, {wheel filename: sha256}) from the index."""
    url = f'{index.rstrip("/")}/pypi/{PACKAGE}/json'
    with urllib.request.urlopen(url, timeout=20) as response:
        data = json.load(response)
    wheels = {u['filename']: u['digests']['sha256'] for u in data['urls']
              if u['packagetype'] == 'bdist_wheel'}
    return data['info']['version'], wheels


def changed_files(wheel, site):
    """List files whose installed bytes differ from the wheel's RECORD."""
    with zipfile.ZipFile(wheel) as zf:
        record = next(n for n in zf.namelist()
                      if n.endswith('.dist-info/RECORD'))
        rows = list(csv.reader(io.StringIO(zf.read(record).decode('utf-8'))))
    bad = []
    for name, digest, *_ in rows:
        if not digest:
            continue
        algorithm, _, expected = digest.partition('=')
        path = Path(site) / name
        if not path.is_file():
            bad.append(name)
            continue
        raw = hashlib.new(algorithm, path.read_bytes()).digest()
        if base64.urlsafe_b64encode(raw).rstrip(b'=').decode() != expected:
            bad.append(name)
    return bad


def check(args, report):
    dist = md.distribution(PACKAGE)
    site = Path(dist.locate_file('')).resolve()
    report.update(installed_version=dist.version, python=sys.version,
                  distribution_location=str(site))

    expected, wheels = args.expected, {}
    if not expected:
        expected, wheels = fetch_release(args.index)
    report['expected_version'] = expected
    if dist.version != expected:
        raise RuntimeError(f'installed {dist.version}, expected {expected}')

    origin = importlib.util.find_spec(PACKAGE).origin
    report['module_path'] = origin
    if site not in Path(origin).resolve().parents:
        raise RuntimeError(
            f'import would load {origin}, not the installed wheel in {site}')
    source = os.getenv('METACOUNT_SOURCE', '')
    if source and (Path(source).expanduser() / PACKAGE).is_dir():
        raise RuntimeError(
            f'METACOUNT_SOURCE={source} would replace the installed wheel')

    if args.wheel:
        wheel = Path(args.wheel)
        digest = sha256_file(wheel)
        report.update(wheel=wheel.name, wheel_sha256=digest)
        wanted = args.expected_sha256 or wheels.get(wheel.name)
        if not wanted:
            raise RuntimeError(
                f'no published sha256 for {wheel.name}; offline runs need '
                '--expected-sha256')
        if digest != wanted.lower():
            raise RuntimeError(f'wheel sha256 {digest}, expected {wanted}')
        bad = changed_files(wheel, site)
        if bad:
            raise RuntimeError(
                f'{len(bad)} installed files differ from the wheel: '
                f'{bad[:5]}')

    if args.same_as:
        start = json.loads(Path(args.same_as).read_text(encoding='utf-8'))
        if not str(start.get('status', '')).startswith('PASS'):
            raise RuntimeError(f'{args.same_as} is not a passing receipt')
        for key in ('installed_version', 'wheel_sha256',
                    'distribution_location'):
            if start.get(key) != report.get(key):
                raise RuntimeError(
                    f'{key} changed during the job: {start.get(key)} -> '
                    f'{report.get(key)}')
    return 'PASS_VERSION_AND_WHEEL' if args.wheel else 'PASS_VERSION_ONLY'


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--receipt', required=True, help='JSON receipt to write')
    p.add_argument('--expected', default=os.getenv('MCR_EXPECTED_VERSION', ''),
                   help='required version (env MCR_EXPECTED_VERSION)')
    p.add_argument('--wheel', help='wheel file the environment was built from')
    p.add_argument('--expected-sha256',
                   default=os.getenv('MCR_EXPECTED_SHA256', ''),
                   help='required wheel digest (env MCR_EXPECTED_SHA256)')
    p.add_argument('--same-as', help='receipt written at the start of the job')
    p.add_argument('--index', default=DEFAULT_INDEX,
                   help=f'package index, default {DEFAULT_INDEX}')
    args = p.parse_args(argv)
    report = {'status': 'FAIL', 'package': PACKAGE}
    try:
        report['status'] = check(args, report)
    except Exception as exc:
        report['error'] = repr(exc)
    path = Path(args.receipt)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    path.write_text(text, encoding='utf-8')
    print(text)
    return 0 if report['status'].startswith('PASS') else 1


if __name__ == '__main__':
    raise SystemExit(main())
