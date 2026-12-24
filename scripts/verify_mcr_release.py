"""Fail-closed installed MetaCountRegressor release preflight.

Run after activating an isolated HPC environment. Does not upgrade a shared
Conda environment. For offline HPC nodes set MCR_EXPECTED_VERSION to the
version resolved on a networked submission node. A version check is not a
functional RP integration test.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--receipt', required=True)
    p.add_argument('--expected', default=os.getenv('MCR_EXPECTED_VERSION', ''))
    args = p.parse_args()
    report = {'status': 'FAIL', 'package': 'metacountregressor'}
    try:
        installed = md.version('metacountregressor')
        report['installed_version'] = installed
        expected = args.expected
        if not expected:
            with urllib.request.urlopen('https://<scrubbed-url-domain>/pypi/metacountregressor/json', timeout=20) as response:
                expected = json.load(response)['info']['version']
        report['expected_version'] = expected
        if installed != expected:
            raise RuntimeError(f'Installed {installed}, expected {expected}')
        dist = md.distribution('metacountregressor')
        report['distribution_location'] = str(dist.locate_file(''))
        report['python'] = sys.version
        report['status'] = 'PASS_VERSION_ONLY'
    except Exception as exc:
        report['error'] = repr(exc)
    path = Path(args.receipt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'PASS_VERSION_ONLY' else 1


if __name__ == '__main__':
    raise SystemExit(main())
