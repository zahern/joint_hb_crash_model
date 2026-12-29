"""Apply bounded prose edits to preprint_main.tex; refuse ambiguous matches.
Run: python manuscript_revisions/apply_findings_first.py
Original source is preserved as preprint_main.before_findings_first.tex.bak.
Targets both the older GitHub main source and the latest local source.
"""
from pathlib import Path
import re

root = Path(__file__).resolve().parent.parent
path = root / 'preprint_main.tex'
with path.open('r', encoding='utf-8', newline='') as handle:
    text = handle.read()
backup = root / 'preprint_main.before_findings_first.tex.bak'
abstract = (root / 'manuscript_revisions/findings_first_abstract.tex').read_text(encoding='utf-8').strip()
replacements = {
    r'\subsection{Can hard braking predict crashes?}': r'\subsection{Incremental Predictive Contribution of Hard Braking}',
    r'\subsection{Does the relationship transfer geographically?}': r'\subsection{Geographic Transferability of Crash-Risk Predictions}',
    r'\subsection{Is hard braking structurally equivalent to crashes?}': r'\subsection{Structural Differences Between Hard-Braking and Crash Models}',
    r'\subsection{Proxy verdict}': r'\subsection{Synthesis of Surrogate Validity Evidence}',
}
claims = {
    'Hard braking adds information to a crash model that geometry and traffic alone do not provide.': 'The contribution of hard braking depends on whether the predictor is observed directly or generated from geometry, and on the treatment of crash exposure.',
    'Hard braking transfers; the calibrated crash model does not.': 'Geographic transfer varies by response, model specification and exposure treatment.',
    'This indicates that the hard-braking signal captures crash-relevant information beyond what the final specification alone explains, providing evidence for hard braking as a crash surrogate.': 'This in-sample result concerns a geometry-predicted braking term and does not establish incremental information from observed braking or validate it as a crash surrogate.',
}
if (abstract in text
        and all(new in text for new in replacements.values())
        and all(old not in text for old in replacements)
        and all(old not in text for old in claims)):
    print('preprint_main.tex already has the findings-first edits; no changes written')
    raise SystemExit(0)
if backup.exists():
    raise SystemExit('Backup exists: refuse to overwrite; inspect the existing revision')
pattern = r'(?<=\\noindent )[^\r\n]*?(?=\r?\n\s*% ---------- Introduction ----------)'
# Match the original abstract paragraph without touching surrounding line endings.
openings = (
    'Hard braking shows clear residual dependence with crashes',
    'Hard braking passes the information tests and fails the structural-equivalence tests:',
)
match = re.search(pattern, text, re.S)
if not match or not any(anchor in match.group(0) for anchor in openings):
    raise SystemExit('Expected original abstract not found; no changes written')
text = text[:match.start()] + abstract + text[match.end():]
for old, new in replacements.items():
    if text.count(old) != 1:
        raise SystemExit(f'Expected one occurrence of {old!r}; no changes written')
    text = text.replace(old, new)
# Replace the three overclaims when present; the latest local source already has corrected claims.
for old, new in claims.items():
    if old in text:
        if text.count(old) != 1:
            raise SystemExit(f'Ambiguous claim anchor: {old[:50]}')
        text = text.replace(old, new)
backup.write_bytes(path.read_bytes())
with path.open('w', encoding='utf-8', newline='') as handle:
    handle.write(text)
print('Updated preprint_main.tex; original saved to', backup)
