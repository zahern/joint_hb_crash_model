"""Behavioural tests for verify_mcr_release.py.

Each test runs the real script in a subprocess against a small wheel that is
built and unpacked here, and a local HTTP server standing in for PyPI. No
network access and no installed metacountregressor are needed.

Run: python -m pytest scripts/test_verify_mcr_release.py
"""
import base64
import hashlib
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import zipfile

import pytest

SCRIPT = Path(__file__).parent / 'verify_mcr_release.py'
NAME = 'metacountregressor'


def _record_hash(data):
    raw = hashlib.sha256(data).digest()
    return 'sha256=' + base64.urlsafe_b64encode(raw).rstrip(b'=').decode()


def make_wheel(folder, version, body='VALUE = 1\n'):
    info = f'{NAME}-{version}.dist-info'
    files = {
        f'{NAME}/__init__.py': body.encode(),
        f'{info}/METADATA':
            f'Metadata-Version: 2.1\nName: {NAME}\nVersion: {version}\n'.encode(),
        f'{info}/WHEEL': b'Wheel-Version: 1.0\n',
    }
    record = ''.join(f'{n},{_record_hash(d)},{len(d)}\n'
                     for n, d in files.items()) + f'{info}/RECORD,,\n'
    files[f'{info}/RECORD'] = record.encode()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{NAME}-{version}-py3-none-any.whl'
    with zipfile.ZipFile(path, 'w') as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


def install(wheel, site):
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(site)
    return site


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(tmp_path, site, *args, name='receipt.json', path=None, source=''):
    env = {k: v for k, v in os.environ.items() if not k.startswith('MCR_')}
    env['PYTHONPATH'] = path or str(site)
    env['METACOUNT_SOURCE'] = str(source)
    receipt = tmp_path / name
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), '--receipt', str(receipt), *args],
        env=env, capture_output=True, text=True, timeout=60)
    assert receipt.exists(), proc.stderr
    return proc.returncode, json.loads(receipt.read_text(encoding='utf-8'))


@pytest.fixture
def good(tmp_path):
    wheel = make_wheel(tmp_path / 'dist', '9.9.1')
    return wheel, install(wheel, tmp_path / 'site')


@pytest.fixture
def index():
    servers = []

    def start(version, wheel):
        payload = json.dumps({
            'info': {'version': version},
            'urls': [
                {'packagetype': 'sdist', 'filename': 'x.tar.gz',
                 'digests': {'sha256': 'f' * 64}},
                {'packagetype': 'bdist_wheel', 'filename': wheel.name,
                 'digests': {'sha256': sha(wheel)}}]}).encode()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                ok = self.path == f'/pypi/{NAME}/json'
                self.send_response(200 if ok else 404)
                self.end_headers()
                self.wfile.write(payload if ok else b'')

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return f'http://127.0.0.1:{srv.server_port}'

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def test_default_index_is_the_real_pypi_host():
    out = subprocess.run([sys.executable, str(SCRIPT), '--help'],
                         capture_output=True, text=True, timeout=60).stdout
    assert 'https://pypi.org' in out
    assert '<' not in out.split('https://')[1].split()[0]


def test_version_match_without_wheel_is_version_only(tmp_path, good):
    code, rep = run(tmp_path, good[1], '--expected', '9.9.1')
    assert (code, rep['status']) == (0, 'PASS_VERSION_ONLY')


def test_version_mismatch_fails(tmp_path, good):
    code, rep = run(tmp_path, good[1], '--expected', '9.9.2')
    assert (code, rep['status']) == (1, 'FAIL')
    assert '9.9.1' in rep['error'] and '9.9.2' in rep['error']


def test_latest_version_and_hash_come_from_the_index(tmp_path, good, index):
    wheel, site = good
    code, rep = run(tmp_path, site, '--index', index('9.9.1', wheel),
                    '--wheel', str(wheel))
    assert (code, rep['status']) == (0, 'PASS_VERSION_AND_WHEEL')
    assert rep['wheel_sha256'] == sha(wheel)


def test_stale_install_fails_against_newer_index(tmp_path, good, index):
    code, rep = run(tmp_path, good[1], '--index', index('9.9.2', good[0]))
    assert (code, rep['status']) == (1, 'FAIL')


def test_unreachable_index_fails_closed(tmp_path, good):
    code, rep = run(tmp_path, good[1], '--index', 'http://127.0.0.1:9')
    assert (code, rep['status']) == (1, 'FAIL')


def test_wheel_hash_mismatch_fails(tmp_path, good):
    wheel, site = good
    code, rep = run(tmp_path, site, '--expected', '9.9.1',
                    '--wheel', str(wheel), '--expected-sha256', '0' * 64)
    assert (code, rep['status']) == (1, 'FAIL')
    assert 'sha256' in rep['error']


def test_offline_wheel_without_a_reference_hash_fails(tmp_path, good):
    wheel, site = good
    code, rep = run(tmp_path, site, '--expected', '9.9.1',
                    '--wheel', str(wheel))
    assert (code, rep['status']) == (1, 'FAIL')


def test_installed_code_edited_after_install_fails(tmp_path, good):
    wheel, site = good
    (site / NAME / '__init__.py').write_text('VALUE = 2\n')
    code, rep = run(tmp_path, site, '--expected', '9.9.1',
                    '--wheel', str(wheel), '--expected-sha256', sha(wheel))
    assert (code, rep['status']) == (1, 'FAIL')
    assert '__init__.py' in rep['error']


def test_end_of_job_receipt_must_match_the_start(tmp_path, good):
    wheel, site = good
    args = ('--expected', '9.9.1', '--wheel', str(wheel),
            '--expected-sha256', sha(wheel))
    assert run(tmp_path, site, *args, name='start.json')[0] == 0
    same = run(tmp_path, site, *args, '--same-as',
               str(tmp_path / 'start.json'), name='end.json')
    assert same[0] == 0
    # A different build of the same version replaces the package mid-job.
    other = make_wheel(tmp_path / 'other', '9.9.1', 'VALUE = 3\n')
    install(other, site)
    code, rep = run(tmp_path, site, '--expected', '9.9.1',
                    '--wheel', str(other), '--expected-sha256', sha(other),
                    '--same-as', str(tmp_path / 'start.json'),
                    name='end2.json')
    assert (code, rep['status']) == (1, 'FAIL')
    assert 'changed' in rep['error']


def test_source_checkout_shadowing_the_wheel_fails(tmp_path, good):
    checkout = tmp_path / 'checkout'
    (checkout / NAME).mkdir(parents=True)
    (checkout / NAME / '__init__.py').write_text('VALUE = 5\n')
    code, rep = run(tmp_path, good[1], '--expected', '9.9.1',
                    path=os.pathsep.join([str(checkout), str(good[1])]))
    assert (code, rep['status']) == (1, 'FAIL')
    assert 'checkout' in rep['error']
    # _metacount_source.activate() would put this checkout first at run time.
    code, rep = run(tmp_path, good[1], '--expected', '9.9.1',
                    source=checkout)
    assert (code, rep['status']) == (1, 'FAIL')
    assert 'METACOUNT_SOURCE' in rep['error']
