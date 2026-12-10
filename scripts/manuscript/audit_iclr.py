"""Read-only consistency check for the additional editable ICLR source."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'docs/paper/iclr'


def main():
    template = json.loads((PAPER / 'template-manifest.json').read_text())
    for name, record in template['files'].items():
        raw = (PAPER / name).read_bytes()
        assert len(raw) == record['size'] and hashlib.sha256(raw).hexdigest() == record['sha256'], name
    files = list((PAPER / 'sections').glob('*.tex')) + [PAPER / 'main.tex'] + list((PAPER / 'tables').glob('*.tex'))
    alltext = '\n'.join(p.read_text(encoding='utf-8') for p in files)
    assert not any(x in alltext for x in [r'\extralength', r'\Title{', r'\begin{adjustwidth}', r'\reftitle{', 'Supplementary Table~S'])
    labels = re.findall(r'\\label\{([^}]+)\}', alltext)
    refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', alltext)
    assert len(labels) == len(set(labels)), 'Duplicate label'
    assert set(refs) <= set(labels), set(refs) - set(labels)
    for target in re.findall(r'\\input\{([^}]+)\}', alltext):
        assert (PAPER / (target if target.endswith('.tex') else target + '.tex')).is_file(), target
    bib = (PAPER / 'references.bib').read_text(encoding='utf-8')
    keys = re.findall(r'@\w+\{([^,]+),', bib)
    cited = {k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', alltext) for k in group.split(',')}
    verified = json.loads((ROOT / 'docs/paper/english/reference-verification.json').read_text(encoding='utf-8'))
    expected_keys = {record['key'] for record in verified}
    assert len(keys) == len(set(keys)) == len(verified) and cited == set(keys) == expected_keys
    assert bib == (ROOT / 'docs/paper/english/references.bib').read_text(encoding='utf-8')
    for md in PAPER.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)', md.read_text(encoding='utf-8')):
            if '://' not in target:assert (md.parent / target).resolve().exists(), target
    table = alltext.split(r'\label{tab:main}', 1)[1].split(r'\bottomrule', 1)[0]
    rows = [[float(x) for x in re.findall(r'0\.\d{4,}', line)] for line in table.splitlines() if ' & ' in line]
    rows = [r for r in rows if len(r) == 4]
    evidence = json.loads((ROOT / 'docs/paper/english/evidence.json').read_text())
    assert len(rows) == len(evidence['main']) == 10
    for row, expected in zip(rows, evidence['main']):
        assert all(abs(a-b) <= 5.01e-7 for a, b in zip(row, expected[2])), expected[0]
    figures = json.loads((PAPER / 'figure-provenance.json').read_text())
    for name, record in figures['files'].items():
        path = PAPER / name
        if path.exists():assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'], name
    guard = ROOT / 'tmp/iclr-conversion/journal-source-guard.json'
    if guard.exists():
        for name, digest in json.loads(guard.read_text()).items():assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    print(f'PASS official ICLR bytes; complete editable inputs; {len(keys)} verified citations; 40 accuracy cells; labels; journal snapshot')


if __name__ == '__main__':main()
