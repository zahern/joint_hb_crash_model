"""Lightweight contract check for release verifier; no synthetic wheel mocking."""
from pathlib import Path


def test_script_contract():
    text = (Path(__file__).parent / 'verify_mcr_release.py').read_text()
    assert "md.version('metacountregressor')" in text
    assert 'PASS_VERSION_ONLY' in text
    assert 'urllib.request.urlopen' in text
    assert 'pip install' not in text


if __name__ == '__main__':
    test_script_contract()
    print('release verifier contract passed')
