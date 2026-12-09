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
    main_table=texts['manuscript.tex'].split(r'\label{tab:main}',1)[1].split(r'\bottomrule',1)[0]
    table_values=[[float(x) for x in re.findall(r'0\.\d{4,}',line)] for line in main_table.splitlines() if ' & ' in line]
    table_values=[v for v in table_values if len(v)==4]
    assert len(table_values)==len(evidence['main'])==10
    for got,expected in zip(table_values,evidence['main']):
        assert all(abs(x-y)<=5.01e-7 for x,y in zip(got,expected[2])),expected[0]
    # Check publication summaries against the retained original main report too.
    draft=(ROOT/'docs/paper/draft.md').read_text(encoding='utf-8')
    section=draft.split('### 5.1',1)[1].split('### 5.2',1)[0]
    source_rows=[(line,[float(x) for x in re.findall(r'0\.\d+',line)]) for line in section.splitlines() if line.startswith('|')]
    source_rows=[r for r in source_rows if len(r[1])==4]
    predicates=[lambda l,v:abs(v[0]-.037293)<1e-8 and abs(v[1]-.021210)<1e-8,
                lambda l,v:'EMixed RNA' in l,lambda l,v:'DWLS' in l and 'pooled' in l,
                lambda l,v:'DWLS' in l and 'CPM' in l,lambda l,v:'RNA-Sieve' in l,
                lambda l,v:'BLEND' in l and 'mixSQP' in l,lambda l,v:'BLEND' in l and 'EMMAP' in l,
                lambda l,v:'BayesPrism' in l,lambda l,v:'State SE-600M' in l,
                lambda l,v:'Geneformer' in l and '104M' in l]
    for expected,predicate in zip(evidence['main'],predicates):
        selected=next((v for l,v in source_rows if predicate(l,v)),None)
        assert selected is not None and all(abs(x-y)<=5.01e-7 for x,y in zip(selected,expected[2])),expected[0]
    for path in evidence['provenance'].values():assert (ROOT/path).exists(),path
    private_guard=ROOT/'tmp/appendix-goal-protected.json'
    prior=json.loads(private_guard.read_text(encoding='utf-8')) if private_guard.exists() else {}
    for name,digest in prior.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    print('PASS: original template bytes; '+str(len(maincites))+' main references; 40 accuracy cells match retained report; DOI uniqueness; labels; paths; private protected files checked='+str(len(prior)))


if __name__=='__main__':main()
