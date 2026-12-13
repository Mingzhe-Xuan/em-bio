"""Render existing evidence and compile complete ICLR and NC manuscripts under Slurm."""
import argparse,hashlib,json,os,re,shutil,subprocess,sys,zipfile
from pathlib import Path

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--evidence-sha256',required=True)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--figures-from',type=Path)
    p.add_argument('--tex-bin',type=Path,default=Path('/data/users/xmz/em-bio/environments/manuscript-offline-build/.TinyTeX/bin/x86_64-linux'))
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Slurm immutable source required')
    root=Path(__file__).resolve().parents[2]
    assert digest(a.evidence/'completed.json')==a.evidence_sha256
    parent=json.loads((a.evidence/'completed.json').read_text());assert parent['complete'] and parent['job_id']=='4575'
    for name,item in parent['artifacts'].items():
        if name.startswith('data/') and 'source-NLL' not in name:
            f=a.evidence/name;assert f.stat().st_size==item['size'] and digest(f)==item['sha256'],name
    a.output.mkdir(parents=True,exist_ok=False)
    data=a.evidence/'data';asset_manifest=json.loads((a.assets/'manifest.json').read_text())
    for name,sha in asset_manifest.items():assert digest(a.assets/name)==sha
    from figures import render,component_labels
    from tables import write,panels
    rendered=a.output/'figures';archive_parent=None
    if a.figures_from:
        prior=json.loads((a.figures_from/'completed.json').read_text());assert prior['complete']
        assert prior['evidence_manifest_sha256']==a.evidence_sha256
        for name,item in prior['artifacts'].items():
            if name.startswith('figures/'):assert digest(a.figures_from/name)==item['sha256']
        shutil.copytree(a.figures_from/'figures',rendered);meta=prior['figure_metadata']
        archive_parent=a.figures_from/'nature_draft/source-data.zip'
        assert digest(archive_parent)==prior['artifacts']['nature_draft/source-data.zip']['sha256']
    else:meta=render(data,rendered,Path('/data/users/xmz/em-bio/runs/downstream-applications'))
    packages=[];compile_failures=[]
    for style in ['iclr_draft','nature_draft']:
        dest=a.output/style
        shutil.copytree(root/'docs/paper'/style,dest,ignore=shutil.ignore_patterns('build','*.pdf','*.png','*.svg','*.zip','source-data','evidence-manifest.json'))
        shutil.copytree(rendered,dest/'figure',dirs_exist_ok=True)
        for name in asset_manifest:shutil.copy2(a.assets/name,dest/'figure'/name)
        write(data,dest/'tables',root);panels(dest/'sections',meta,data)
        for texfile in dest.rglob('*.tex'):
            text=texfile.read_text(encoding='utf-8')
            if any(ord(c)<32 and c not in '\n\r' for c in text):
                raise ValueError('Unexpected control character in TeX: '+str(texfile))
        if archive_parent:
            shutil.copy2(archive_parent,dest/'source-data.zip')
            assert digest(dest/'source-data.zip')==digest(archive_parent)
        else:
            with zipfile.ZipFile(dest/'source-data.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
                for f in data.iterdir():
                    if f.suffix in ['.tsv','.json'] and 'source-NLL' not in f.name:z.write(f,f.name)
                scatter='HbA1c\tbeta_RNA\n'+''.join(str(r['HbA1c'])+'\t'+str(r['beta_RNA'])+'\n' for r in meta['islet_scatter'])
                z.writestr('islet-primary-scatter.tsv',scatter)
                z.writestr('component-labels.tsv','dataset\toriginal_component_index\tcell_line\n'+''.join(d+'\t'+i+'\t'+name+'\n' for (d,i),name in component_labels().items()))
        manifest={'evidence_manifest_sha256':a.evidence_sha256,'producer':parent['source_commit'],'producer_job':parent['job_id'],
            'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'build_job':os.environ['SLURM_JOB_ID'],
            'models_refitted':False,'scores_recomputed':False,'imagegen_assets':asset_manifest,
            'clinical_parent_sha256':meta['clinical_parent_sha256'],
            'figure_parent':{'path':str(a.figures_from),'manifest_sha256':digest(a.figures_from/'completed.json')} if a.figures_from else None,
            'source_data_archive_parent_sha256':digest(archive_parent) if archive_parent else None,
            'style_reference':'https://arxiv.org/html/2510.24105v1 (organization only; independently written prose)',
            'inputs':{n:v for n,v in parent['artifacts'].items() if n.startswith('data/') and 'source-NLL' not in n}}
        (dest/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2))
        entries=['draft'] if style=='iclr_draft' else ['draft','supplement']
        for entry in entries:
            result=subprocess.run([sys.executable,str(dest/'compile.py'),'--tex-bin',str(a.tex_bin),'--entry',entry])
            if result.returncode:compile_failures.append({'style':style,'entry':entry,'exit_code':result.returncode})
        packages.append(dest)
    if compile_failures:
        (a.output/'compile-failures.json').write_text(json.dumps(compile_failures,indent=2))
        raise RuntimeError('Compilation failed: '+str(compile_failures))
    import fitz
    audit={}
    for folder in packages:
        for pdf in folder.glob('*.pdf'):
            doc=fitz.open(pdf);pages=[]
            for i,page in enumerate(doc):
                words=page.get_text('words');blocks=page.get_text('dict')['blocks'];images=[b for b in blocks if b['type']==1]
                pages.append({'page':i+1,'words':len(words),'characters':len(page.get_text()),'images':len(images),'text_bottom':max([w[3] for w in words] or [0]),'page_height':page.rect.height})
                if not words:raise ValueError('Blank PDF page '+str(pdf)+':'+str(i+1))
            audit[str(pdf.relative_to(a.output))]=pages
    (a.output/'page-audit.json').write_text(json.dumps(audit,indent=2))
    files={str(f.relative_to(a.output)):{'size':f.stat().st_size,'sha256':digest(f)} for f in a.output.rglob('*') if f.is_file()}
    (a.output/'completed.json').write_text(json.dumps({'complete':True,'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'evidence_manifest_sha256':a.evidence_sha256,'figure_metadata':meta,'artifacts':files},indent=2))
    print('COMPLETE',a.output)

if __name__=='__main__':main()
