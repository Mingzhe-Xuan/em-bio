"""Small, read-only source audit for the authored manuscript package."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'docs/paper/english'


def main():
    template=json.loads((PAPER/'template-manifest.json').read_text(encoding='utf-8'))
    for name,r in template['files'].items():
        raw=(PAPER/name).read_bytes()
        assert len(raw)==r['size'] and hashlib.sha256(raw).hexdigest()==r['sha256'],name
    original=ROOT/'docs/paper/MDPI_template_ACS.zip'
    if original.exists():
        assert hashlib.sha256(original.read_bytes()).hexdigest()==template['archive_sha256']
        with zipfile.ZipFile(original) as z:
            for n in template['files']:assert (PAPER/n).read_bytes()==z.read(n),n
    bib=(PAPER/'references.bib').read_text(encoding='utf-8')
    keys=set(re.findall(r'@\w+\{([^,]+),',bib))
    verified=json.loads((PAPER/'reference-verification.json').read_text(encoding='utf-8'))
    assert len(keys)>40 and len(keys)==len(verified)==len({r['doi'].lower() for r in verified})
    assert keys=={r['key'] for r in verified}
    texts={f.name:f.read_text(encoding='utf-8') for f in PAPER.glob('*.tex')}
    allcites=set()
    for n,s in texts.items():
        cites={k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}',s) for k in group.split(',')}
        assert cites<=keys,(n,cites-keys)
        allcites|=cites
        labels=re.findall(r'\\label\{([^}]+)\}',s)
        refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',s)
        assert len(labels)==len(set(labels)),n
        assert set(refs)<=set(labels) or n=='supporting-information.tex',(n,set(refs)-set(labels))
        assert s.count(r'\begin{figure}')==s.count(r'\end{figure}')
        assert s.count(r'\begin{adjustwidth}')==s.count(r'\end{adjustwidth}')
        assert not any(t in s for t in ['\\TitleCitation','\\AuthorCitation','turn525','TODO','TBD'])
    maincites={k.strip() for g in re.findall(r'\\cite\w*\{([^}]+)\}',texts['manuscript.tex']) for k in g.split(',')}
    assert len(maincites)>40
    for md in PAPER.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf-8')):
            if '://' not in target:assert (md.parent/target).resolve().exists(),target
    evidence=json.loads((PAPER/'evidence.json').read_text(encoding='utf-8'))
    for path in evidence['provenance'].values():assert (ROOT/path).exists(),path
    private_guard=ROOT/'tmp/appendix-goal-protected.json'
    prior=json.loads(private_guard.read_text(encoding='utf-8')) if private_guard.exists() else {}
    for name,digest in prior.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    print('PASS: original template bytes; '+str(len(maincites))+' cited main references; DOI uniqueness; labels; paths; private protected files checked='+str(len(prior)))


if __name__=='__main__':main()
