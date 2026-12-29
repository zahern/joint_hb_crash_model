"""Apply bounded prose edits to preprint_main.tex; refuse ambiguous matches.
Run: python manuscript_revisions/apply_findings_first.py
Original source is preserved as preprint_main.before_findings_first.tex.
"""
from pathlib import Path
import re

root = Path(__file__).resolve().parent.parent
path = root / 'preprint_main.tex'
text = path.read_text(encoding='utf-8')
backup = root / 'preprint_main.before_findings_first.tex'
if backup.exists():
    raise SystemExit('Backup exists: refuse to overwrite; inspect the existing revision')
abstract = (root / 'manuscript_revisions/findings_first_abstract.tex').read_text(encoding='utf-8').strip()
pattern = r'(?<=\\noindent )[^\n]*?(?=\n\s*% ---------- Introduction ----------)'
# Match the entire original abstract paragraph and its blank lines.
match = re.search(pattern, text, re.S)
if not match or 'Hard braking passes the information tests' not in match.group(0):
    raise SystemExit('Expected original abstract not found; no changes written')
text = text[:match.start()] + abstract + '\n\n' + text[match.end():]
replacements = {
    r'\\subsection{Can hard braking predict crashes?}': r'\\subsection{Incremental Predictive Contribution of Hard Braking}',
    r'\\subsection{Does the relationship transfer geographically?}': r'\\subsection{Geographic Transferability of Crash-Risk Predictions}',
    r'\\subsection{Is hard braking structurally equivalent to crashes?}': r'\\subsection{Structural Differences Between Hard-Braking and Crash Models}',
    r'\\subsection{Proxy verdict}': r'\\subsection{Synthesis of Surrogate Validity Evidence}',
}
for old, new in replacements.items():
    if text.count(old) != 1:
        raise SystemExit(f'Expected one occurrence of {old!r}; no changes written')
    text = text.replace(old, new)
# Replace the two most consequential overclaims without changing numerical tables.
claims = {
    'Hard braking adds information to a crash model that geometry and traffic alone do not provide.': 'The contribution of hard braking depends on whether the predictor is observed directly or generated from geometry, and on the treatment of crash exposure.',
    'Hard braking transfers; the calibrated crash model does not.': 'Geographic transfer varies by response, model specification and exposure treatment.',
    'This indicates that the hard-braking signal captures crash-relevant information beyond what the final specification alone explains, providing evidence for hard braking as a crash surrogate.': 'This in-sample result concerns a geometry-predicted braking term and does not establish incremental information from observed braking or validate it as a crash surrogate.',
}
for old, new in claims.items():
    if text.count(old) != 1:
        raise SystemExit(f'Expected one occurrence of claim: {old[:50]}')
    text = text.replace(old, new)
backup.write_text(path.read_text(encoding='utf-8'), encoding='utf-8')
path.write_text(text, encoding='utf-8')
print('Updated preprint_main.tex; original saved to', backup)
