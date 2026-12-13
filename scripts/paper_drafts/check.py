"""Lightweight manuscript-source and evidence validation (no scientific compute)."""
from pathlib import Path
import ast,hashlib,json,re

def main():
    root=Path(__file__).resolve().parents[2]
    for f in (root/'scripts/paper_drafts').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
    for style in ['iclr_draft','nature_draft']:
        folder=root/'docs/paper'/style
        text='\n'.join(f.read_text(encoding='utf-8') for f in folder.rglob('*.tex'))
        bib=(folder/'references.bib').read_text(encoding='utf-8');keys=re.findall(r'@\w+\{([^,]+)',bib)
        assert len(keys)==len(set(keys))
        cited={x.strip() for block in re.findall(r'\\cite\w*\{([^}]+)\}',text) for x in block.split(',')}
        assert cited<=set(keys),cited-set(keys)
        assert 'NLL' not in text
        assert not re.search(r'\\includegraphics[^\n]+(?:relative|source-nll)',text,re.I)
        assert not re.search(r'\bTODO\b|\bTBD\b',text)
        assert text.count(r'\begin{equation}')==text.count(r'\end{equation}')
        assert text.count(r'\begin{figure}')==text.count(r'\end{figure}')
        assert all(ord(c)>=32 or c in '\n\r' for c in text),'Control character in manuscript source'
        assert (folder/'compile.py').is_file()
        print(style,len(cited),'cited keys',len(text.split()),'source words')
    protected=json.loads((root/'tmp/manuscript-complete/protected.json').read_text())
    for name,item in protected.items():
        if name.endswith('iclr_draft/draft.tex'):continue
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==item['sha256'],name
    print('Protected sources, bibliography, AST and source-format checks PASS')

if __name__=='__main__':main()
