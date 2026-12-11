"""Compile reviewable MDPI sources with both figure styles, inside Slurm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile


LABELS={'shared_count4':'CSPA','emixed-rna':'EMixed-RNA','dwls-author-python':'DWLS pooled',
 'dwls-mean-cpm':'DWLS mean CPM','rna-sieve':'RNA-Sieve','bayesprism-full-rna':'BayesPrism',
 'blend-default-full-rna':'BLEND default','blend-emmap-full-rna':'BLEND EM-MAP',
 'blade-source-panel-rna':'BLADE source-panel RNA','mead-core':'MEAD core',
 'mead-native-weighted':'MEAD native weighted','dcq-positive-adaptation':'DCQ positive adaptation',
 'epic':'EPIC','epic-variance':'EPIC variance',
 'state100m|frozen':'State 100M frozen','state600m|frozen':'State 600M frozen',
 'state100m|lora':'State 100M LoRA','state600m|lora':'State 600M LoRA',
 'geneformer-v1|frozen':'Geneformer V1 frozen','geneformer-v1|pseudo':'Geneformer V1 pseudo',
 'geneformer-cancer104m|frozen':'Geneformer 104M frozen','geneformer-cancer104m|pseudo':'Geneformer 104M pseudo'}


def verify_figures(directory,evidence):
    manifest=json.loads((directory/'completed.json').read_text(encoding='utf-8'))
    expected={style+'/'+name+'.'+ext for style in ['nature','icml']
              for name in ['figure1-overview','figure2-accuracy','figure3-biology','figure4-state-sensitivity','figure5-efficiency'] for ext in ['pdf','svg']}
    expected|={'nature-figure-gallery.pdf','icml-figure-gallery.pdf'}
    if (set(manifest['artifacts'])!=expected or manifest['styles']!=['nature','icml']
            or manifest['scientific_models_refitted'] is not False
            or not re.fullmatch('[0-9a-f]{40}',manifest.get('source_commit',''))
            or not str(manifest.get('job_id','')).isdigit()
            or manifest['evidence_sha256']!=hashlib.sha256(evidence).hexdigest()):
        raise ValueError('Exact two-style figure set and matching manuscript evidence required')
    for name,record in manifest['artifacts'].items():
        raw=(directory/name).read_bytes()
        if len(raw)!=record['size'] or hashlib.sha256(raw).hexdigest()!=record['sha256']:
            raise ValueError('Figure size/SHA mismatch: '+name)
    return manifest


def timing_table(e,dataset,method_name='CSPA'):
    if method_name not in ['CSPA','GPGA']:raise ValueError('Unsupported manuscript method name')
    rows=sorted([x for x in e['efficiency'] if x['dataset']==dataset],key=lambda r:(r['method']!='shared_count4',LABELS[r['method']]))
    if len(rows)!=22:raise ValueError('All 22 original timing methods required')
    title=dataset.title()
    text=[r'\begin{table}[H]',r'\begin{adjustwidth}{-\extralength}{0cm}',
          r'\caption{Full '+title+r' timing ledger. Cold and warm times are seconds; CPU and GPU memory are MiB. QPS is serial resident throughput. Error is the timed query RMSE. NA retains an incomplete measured group.}\label{tab:cost-'+dataset+'}',
          r'\centering\footnotesize',r'\begin{tabularx}{\linewidth}{Xrrrrrrr}\toprule',
          r'Pipeline & Cold & Warm & CPU & GPU & QPS & Error & Batch\\\midrule']
    fields=['cold_full_pipeline_seconds_median','warm_query_seconds_median','sampled_process_tree_peak_RSS_bytes','peak_cuda_allocated_bytes','warm_serial_queries_per_second','cold_same_query_RMSE_median']
    for r in rows:
        vals=[]
        for f in fields:
            v=r.get(f)
            if not r['complete'] or v is None:vals.append('NA' if not r['complete'] else '--')
            elif 'bytes' in f:vals.append(f'{v/1024**2:.1f}')
            elif 'RMSE' in f:vals.append(f'{v:.6f}')
            else:vals.append(f'{v:.3f}')
        batch='B' if r['method'] in ['bayesprism-full-rna','blend-emmap-full-rna'] else 'A'
        label=method_name if r['method']=='shared_count4' else LABELS[r['method']]
        text.append(label+' & '+' & '.join(vals)+' & '+batch+r'\\')
    text.extend([r'\bottomrule\end{tabularx}',r'\end{adjustwidth}',r'\end{table}'])
    return '\n'.join(text)+'\n'


def package_source(work,target):
    """Package standalone TeX inputs and editable vectors, without build records."""
    names=['manuscript.tex','supporting-information.tex','references.bib']
    if (work/'compile.py').is_file():names.append('compile.py')
    if (work/'applications-evidence.json').is_file():names.append('applications-evidence.json')
    for folder in ['Definitions','tables']:
        names.extend(p.relative_to(work).as_posix() for p in (work/folder).rglob('*') if p.is_file())
    names.extend(p.relative_to(work).as_posix() for style in ['nature','icml']
                 for p in (work/'figures'/style).glob('*') if p.suffix in ['.pdf','.svg'])
    instructions=(
        '# Standalone MDPI manuscript source\n\n'
        'The supplied publisher Definitions files are preserved byte for byte.\n'
        'Author, affiliation, correspondence, funding, CRediT and conflict fields\n'
        'are marked for completion. Select the target journal in documentclass.\n\n'
        'With Python and a complete TeX Live installation, run here:\n\n'
        '    python compile.py\n\n'
        'This builds both article styles and supporting information in build/.\n'
        'It preserves all user-edited TeX, bibliography, tables and figures.\n'
        'Alternatively compile the default Nature article with standard tools:\n\n'
        '    pdflatex manuscript\n    bibtex manuscript\n'
        '    pdflatex manuscript\n    pdflatex manuscript\n\n'
        'Repeat for supporting-information. The main source defaults to Nature\n'
        'figures. To use ICML figures, change the figurestyle default from nature\n'
        'to icml. Both figure sets include vector PDF and editable SVG files.\n'
        'Scientific code and evidence: https://github.com/Mingzhe-Xuan/em-bio\n')
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(names):archive.write(work/name,name)
        archive.writestr('BUILD.md',instructions)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--figures',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--tex-bin',type=Path,required=True);p.add_argument('--applications',type=Path);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Compilation requires Slurm')
    if not a.source.is_absolute():a.source=Path(__file__).resolve().parents[2]/a.source
    figure_proof=verify_figures(a.figures,(a.source/'evidence.json').read_bytes())
    method=re.search(r'\\newcommand\{\\method\}\{(CSPA|GPGA)\}',(a.source/'manuscript.tex').read_text(encoding='utf-8'))
    if not method:raise ValueError('A recognized manuscript method macro is required')
    method_name=method.group(1)
    if figure_proof.get('method_display_name','CSPA')!=method_name:raise ValueError('Figure and manuscript method names differ')
    if a.output.exists():raise ValueError('Fresh build directory required')
    a.output.mkdir(parents=True);work=a.output/'work';shutil.copytree(a.source,work,ignore=shutil.ignore_patterns('*.pdf','*.aux','*.log','*.out','*.blg','*.bbl','figures','build'))
    # The supplied class uses an ORCID PDF even though source/build PDFs are excluded.
    shutil.copy2(a.source/'Definitions/logo-orcid.pdf',work/'Definitions/logo-orcid.pdf')
    shutil.copytree(a.figures,work/'figures',ignore=shutil.ignore_patterns('completed.json','*-figure-gallery.pdf'))
    application_proof=None
    if a.applications:
        from emfm.evaluation.downstream_applications.presentation import stage_application_assets
        application_proof=stage_application_assets(a.applications,work/'figures',(work/'applications-evidence.json').read_bytes())
    (work/'tables').mkdir(exist_ok=True)
    e=json.loads((work/'evidence.json').read_text(encoding='utf-8'))
    for d in ['kang','baron']:(work/'tables'/('efficiency-'+d+'.tex')).write_text(timing_table(e,d,method_name),encoding='utf-8')
    env=os.environ.copy();env['PATH']=str(a.tex_bin.resolve())+os.pathsep+env['PATH'];env['max_print_line']='160'
    for name in ['TEXMFVAR','TEXMFCONFIG','TEXMFHOME']:
        cache=work/name.lower();cache.mkdir();env[name]=str(cache.resolve())
    env.pop('ALL_PROXY',None);env.pop('HTTP_PROXY',None);env.pop('HTTPS_PROXY',None)
    commands=[]
    def run(args,log):
        with (a.output/log).open('w',encoding='utf-8') as f:
            r=subprocess.run(args,cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,text=True)
        commands.append({'argv':args,'returncode':r.returncode,'log':log})
        if r.returncode:raise RuntimeError('Build failed: '+log)
    try:
        for name,args in [('filename-database',['mktexlsr']),('font-maps',['updmap-sys']),('pdflatex-format',['fmtutil-sys','--byfmt','pdflatex'])]:run(args,name+'.log')
        run([os.sys.executable,str((work/'compile.py').resolve()),'--tex-bin',str(a.tex_bin.resolve())], 'editable-compile.log')
        receipt=json.loads((work/'build/compile-receipt.json').read_text(encoding='utf-8'))
        for job in receipt['targets']:
            shutil.copy2(work/'build'/(job+'.pdf'),a.output/(job+'.pdf'))
        shutil.copy2(work/'build/compile-receipt.json',a.output/'compile-receipt.json')
        package_source(work,a.output/'cspa-manuscript-source.zip')
        status={'complete':True,'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'figure_source_commit':figure_proof['source_commit'],'figure_job_id':figure_proof['job_id'],'figure_evidence_sha256':figure_proof['evidence_sha256'],'application_figures':application_proof,'commands':commands}
    except BaseException as exc:
        (a.output/'build-status.json').write_text(json.dumps({'complete':False,'error':str(exc),'commands':commands},indent=2)+'\n');raise
    status['artifacts']={p.name:{'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in a.output.iterdir() if p.suffix in ['.pdf','.zip']}
    (a.output/'build-status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    print('BOTH_MDPI_FIGURE_STYLES_AND_SUPPORTING_PDF_COMPLETE')


if __name__=='__main__':main()
