"""Receipts must name the code that ran, not just the installed wheel.

Run: python -m pytest test_mcr_provenance.py
"""
import mcr_provenance as MP


def _package(root):
    pkg = root / 'metacountregressor'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text('')
    return str(pkg / '__init__.py')


def test_wheel_is_reported_as_the_installed_distribution(tmp_path):
    site = tmp_path / 'site-packages'
    rec = MP.engine_source(_package(site), '1.0.228', str(site))
    assert rec == {'mcr_source': 'wheel', 'mcr_version': '1.0.228'}


def test_checkout_reports_its_own_version_not_the_wheels(tmp_path):
    checkout = tmp_path / 'MetaCount'
    origin = _package(checkout)
    (checkout / 'version.txt').write_text('1.0.229\n')
    rec = MP.engine_source(origin, '1.0.228', str(tmp_path / 'site-packages'))
    assert rec['mcr_source'].startswith('checkout')
    assert rec['mcr_version'] == '1.0.229'


def test_checkout_without_a_version_is_not_given_the_wheels(tmp_path):
    origin = _package(tmp_path / 'MetaCount')
    rec = MP.engine_source(origin, '1.0.228', str(tmp_path / 'site-packages'))
    assert rec['mcr_version'] == 'unknown'
