"""Build the ICLR editorial revision from an immutable, verified publication parent."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import zipfile

from figures import COLORS, NAMES
from percentages import rmse_axis, render_rmse

PARENT_MANIFEST_SHA = 'bf59c47d99de92d59c79ec7b0eea7e3d4843dedb090e75bc8c8ea499946c1ed6'
DATASETS = ('gse220605', 'baron', 'kang')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tsv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8')), delimiter='\t'))


def encode_tsv(records, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode('utf-8')


def selection_values(archive, selection):
    metrics = json.loads(archive.read('DSSC-main-summary.json'))['metrics']
    chosen = {}
    for dataset in DATASETS:
        record = next(r for r in metrics if r['selector']==selection['selector'] and r['dataset']==dataset)
        run = next(r for r in record['initializations'] if r['initialization']==selection['initialization'])
        assert run['qualified_folds']==record['folds']
        assert run['RMSE']==selection['RMSE'][dataset]
        chosen[dataset] = run['RMSE']
    return chosen


def retained(value):
    """Filter dataset records in a derived export; the sealed parent stays unchanged."""
    if isinstance(value, list):
        return [retained(v) for v in value if not (isinstance(v, dict) and
                (v.get('dataset')=='cellbench' or str(v.get('directory','')).startswith('cellbench_')))]
    if isinstance(value, dict):
        return {k:retained(v) for k,v in value.items() if 'cellbench' not in k.lower()}
    return value


def export_data(archive, destination, selection):
    names = [
        'main-results.tsv', 'main-metric-replay.tsv', 'dataset-protocol.tsv',
        'per-type-errors.tsv', 'prediction-scatter.tsv', 'grouping-controls.tsv',
        'capacity.tsv', 'random-points.json', 'source_response.tsv',
        'functional-programs.tsv', 'term-recurrence.tsv', 'annotation-coverage.tsv',
        'enrichment_all.tsv', 'state-curves.json', 'state-absolute-curves.tsv',
        'state-donor-curves.json', 'state-full-range-areas.json',
        'reference-absolute-errors.tsv', 'DSSC-reference-initializations.tsv',
        'DSSC-reference-summary.json', 'DSSC-main-summary.json',
        'efficiency-matched-DSSC.tsv', 'efficiency-original-ledger.tsv',
        'applications-DSSC-blood-full.json', 'blood-refit-bootstrap.json',
        'islet-primary-scatter.tsv', 'component-labels.tsv',
    ]
    lineage = {}
    exported = {}
    selected = selection_values(archive, selection)
    for name in names:
        raw = archive.read(name)
        if name.endswith('.tsv'):
            fields = next(csv.reader(io.StringIO(raw.decode('utf-8')), delimiter='\t'))
            records = [r for r in tsv(raw) if r.get('dataset')!='cellbench']
            if name=='main-results.tsv':
                for r in records:
                    if r['method']=='DSSC':
                        r.update(RMSE=str(selected[r['dataset']]), RMSE_x100=str(100*selected[r['dataset']]), initialization_SD='', scope='original adopted estimate')
            if name=='main-metric-replay.tsv':
                # This file audits the original macro aggregation; it is not the
                # revision's displayed table. The display selection is separate.
                records = [r for r in records if not r['method'].lower().startswith('dssc')]
            content = encode_tsv(records, fields)
        else:
            content = (json.dumps(retained(json.loads(raw)), indent=2)+'\n').encode()
        assert b'cellbench' not in content.lower(), name
        exported[name] = content
        lineage[name] = {'parent_member':name, 'parent_member_sha256':hashlib.sha256(raw).hexdigest()}
    for scope in ['core', 'full']:
        source = 'applications-DSSC-pancreas-'+scope+'.json'
        records = [r for r in json.loads(archive.read(source)) if r['method']=='GPGA']
        name = 'applications-islet-'+scope+'.json'
        exported[name] = (json.dumps(records,indent=2)+'\n').encode()
        lineage[name] = {'parent_member':source, 'parent_member_sha256':hashlib.sha256(archive.read(source)).hexdigest()}
    application = json.loads(archive.read('applications-GPGA.json'))
    application = {'primary':application['primary'], 'protocol':application['protocol']}
    exported['applications-primary.json'] = (json.dumps(application,indent=2)+'\n').encode()
    exported['main-display-selection.json'] = (json.dumps(selection,indent=2)+'\n').encode()
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as output:
        for name,content in exported.items():
            output.writestr(name,content)
    return lineage, exported


def render(archive, out, *, names=None, learning_only=False):
    names = NAMES if names is None else names
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':8, 'axes.labelsize':8, 'axes.titlesize':8.5,
                        'xtick.labelsize':7.5, 'ytick.labelsize':7.5, 'legend.fontsize':7,
                        'axes.spines.top':False, 'axes.spines.right':False,
                        'pdf.fonttype':42, 'svg.fonttype':'none', 'axes.linewidth':.6})
    main = tsv(archive.read('main-results.tsv'))
    grouping = tsv(archive.read('grouping-controls.tsv'))
    capacity = tsv(archive.read('capacity.tsv'))
    random = json.loads(archive.read('random-points.json'))
    chart_audit = {}

    def save(fig,name):
        for extension in ['pdf','svg']:
            fig.savefig(out/(name+'.'+extension),bbox_inches='tight',pad_inches=.04)
        plt.close(fig)

    def grouping_axis(ax,dataset,letter):
        values = [float(next(r['RMSE_x100'] for r in main if r['method']=='GPGA' and r['dataset']==dataset))]
        values += [float(next(r['RMSE_x100'] for r in grouping if r['dataset']==dataset and r['grouping']==g)) for g in ['common-log','type-log']]
        points = [float(r['RMSE'])*100 for r in random if r['dataset']==dataset and r['M']==4 and r.get('RMSE') is not None]
        assert len(points)==5
        center, sd = statistics.mean(points), statistics.stdev(points)
        values.append(center)
        ax.bar(range(4),values,color=[COLORS[0],'#96afb6','#c4ac8e','#a6a9b1'],width=.65)
        ax.errorbar(3,center,yerr=sd,fmt='none',color='#343c47',capsize=3,lw=.8)
        ax.set_xticks(range(4),['Count','Common log','Type log','Random'],rotation=20,ha='right')
        ax.set(title=letter+'  '+names[dataset]+' grouping',ylabel='RMSE (%)',ylim=(0,None))
        rmse_axis(ax.yaxis)
        ax.set_title(ax.get_title(),loc='left');ax.set_title('')
        assert len(ax.collections)==1  # The SD LineCollection, without scatter PathCollections.
        chart_audit[dataset] = {'random_points':points, 'random_mean':center, 'random_sample_SD':sd,
                                'random_scatter_collections':0, 'error_interval':'mean +/- sample SD'}

    def capacity_axis(ax,dataset,letter):
        records = [r for r in capacity if r['dataset']==dataset]
        ax.plot([int(r['M']) for r in records],[float(r['RMSE_x100']) for r in records],'-o',color=COLORS[0],ms=3.5,lw=1.2)
        ax.set_xscale('log',base=2)
        ax.set_xticks([1,2,4,8,16],['1','2','4','8','16'])
        ax.set(xlabel='Programs M',ylabel='RMSE (%)',ylim=(0,1.12*max(float(r['RMSE_x100']) for r in records)))
        rmse_axis(ax.yaxis)
        ax.set_title(letter+'  '+names[dataset]+' capacity',loc='left')

    fig,axes = plt.subplots(1,2,figsize=(5.5,2.25))
    grouping_axis(axes[0],'baron','a');capacity_axis(axes[1],'baron','b')
    fig.tight_layout(pad=.7,w_pad=1.8);save(fig,'learning')
    fig,axes = plt.subplots(2,2,figsize=(5.5,3.8))
    for j,dataset in enumerate(['gse220605','kang']):
        grouping_axis(axes[0,j],dataset,chr(97+j))
        capacity_axis(axes[1,j],dataset,chr(99+j))
    fig.tight_layout(pad=.7,h_pad=1.0,w_pad=1.6);save(fig,'learning-additional')
    if learning_only:
        return chart_audit

    source = tsv(archive.read('source_response.tsv'))
    records = [r for r in source if r['case_id']=='101|ctrl']
    columns = list(dict.fromkeys((r['type'],r['source_donor']) for r in records))
    matrix = np.full((4,len(columns)),np.nan)
    for r in records:
        matrix[int(r['program']),columns.index((r['type'],r['source_donor']))] = float(r['log2_relative_allocation'])
    assert np.isfinite(matrix).all()
    fig,axes = plt.subplots(2,1,figsize=(5.5,2.9),gridspec_kw={'height_ratios':[1.1,1]})
    ax = axes[0]
    im = ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2)
    types = list(dict.fromkeys(t for t,d in columns))
    positions = [np.mean([i for i,(t,d) in enumerate(columns) if t==ty]) for ty in types]
    short = {'CD14+ Monocytes':'CD14 mono','FCGR3A+ Monocytes':'FCGR3A mono'}
    ax.set_xticks(positions,[short.get(t,t.replace(' cells','')) for t in types],fontsize=7)
    ax.set_yticks(range(4),['P1','P2','P3','P4'])
    ax.set_title('a  Within-type source patterns',loc='left')
    colorbar=fig.colorbar(im,ax=ax,fraction=.035,pad=.02)
    colorbar.set_label('log₂ allocation / exposure',fontsize=7)
    recurrence=tsv(archive.read('term-recurrence.tsv'))
    ax=axes[1]; terms=['cytoplasmic translation','innate immune response'];x=np.arange(2)
    for offset,condition,color in [(-.18,'ctrl',COLORS[0]),(.18,'stim',COLORS[1])]:
        values=[int(next(r['distinct_heldout_donors'] for r in recurrence if r['dataset']=='kang' and r['condition']==condition and r['term'].lower().split(' (')[0]==term)) for term in terms]
        ax.bar(x+offset,values,.34,color=color,label=condition)
    ax.set_xticks(x,['Cytoplasmic translation','Innate immune response'])
    ax.set(ylim=(0,8.8),yticks=[0,4,8],ylabel='Donors / 8')
    ax.set_title('b  Recurrence across donor exclusions',loc='left')
    ax.legend(frameon=False,ncol=2,loc='upper right')
    fig.tight_layout(pad=.7,h_pad=1.4);save(fig,'function')
    chart_audit['function']={'panels':['source allocation','term recurrence'],'example_term_panel':False}
    return chart_audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--figure-parent',type=Path)
    parser.add_argument('--figure-parent-sha')
    parser.add_argument('--tex-bin',type=Path,default=Path('/data/users/xmz/em-bio/environments/manuscript-offline-build/.TinyTeX/bin/x86_64-linux'))
    args=parser.parse_args()
    assert bool(args.figure_parent)==bool(args.figure_parent_sha), 'Figure parent requires an exact manifest SHA'
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('EMFM_JOB_SOURCE_COMMIT'), 'Slurm source snapshot required'
    build_id=os.environ['SLURM_JOB_ID']
    step_id=os.environ.get('SLURM_STEP_ID','')
    if step_id.isdigit():build_id+='.'+step_id
    assert sha(args.parent/'completed.json')==PARENT_MANIFEST_SHA
    parent=json.loads((args.parent/'completed.json').read_text())
    assert parent['complete'] and parent['job_id']=='4580'
    figure_parent=args.figure_parent or args.parent
    figure_manifest=parent
    if args.figure_parent:
        assert sha(figure_parent/'completed.json')==args.figure_parent_sha
        figure_manifest=json.loads((figure_parent/'completed.json').read_text())
        assert figure_manifest['complete']
        figure_evidence=figure_parent/'iclr_draft/evidence-manifest.json'
        assert sha(figure_evidence)==figure_manifest['artifacts']['iclr_draft/evidence-manifest.json']['sha256']
        previous_figure_audit=json.loads(figure_evidence.read_text())['figure_audit']
    repository=Path(__file__).resolve().parents[2]
    source=repository/'docs/paper/iclr_draft'
    selection=json.loads((Path(__file__).parent/'iclr_revision_selection.json').read_text())
    parent_archive=args.parent/'iclr_draft/source-data.zip'
    assert sha(parent_archive)==selection['parent_archive_sha256']==parent['artifacts']['iclr_draft/source-data.zip']['sha256']
    args.output.mkdir(parents=True,exist_ok=False)
    destination=args.output/'iclr_draft'
    shutil.copytree(source,destination,ignore=shutil.ignore_patterns('build','*.pdf','*.png','*.svg','*.zip','evidence-manifest.json'))
    figures=destination/'figure';figures.mkdir(exist_ok=True)
    all_tex='\n'.join(f.read_text(encoding='utf-8') for f in destination.rglob('*.tex'))
    assets=set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',all_tex))
    percentage_figures={'state','state-donors',*[f'type-{d}' for d in DATASETS],
                        *[f'reference-{d}-{s}' for d in ['kang','baron'] for s in ['fixed_original_queries','whole_cohort_deletion']]}
    regenerate={'learning.pdf','learning-additional.pdf','function.pdf',*[name+'.pdf' for name in percentage_figures]}
    for name in (assets if args.figure_parent else assets-regenerate):
        for extension in ([Path(name).suffix] if name.endswith('.png') else ['.pdf','.svg']):
            filename=str(Path(name).with_suffix(extension))
            key='iclr_draft/figure/'+filename
            path=figure_parent/key
            assert sha(path)==figure_manifest['artifacts'][key]['sha256']
            shutil.copy2(path,figures/filename)
    with zipfile.ZipFile(parent_archive) as archive:
        if args.figure_parent:
            chart_audit=previous_figure_audit
        else:
            chart_audit=render(archive,figures)
            chart_audit['percentage_rmse_figures']=render_rmse(archive,figures)
        lineage,exported=export_data(archive,destination/'source-data.zip',selection)
    from tables import main_comparison
    (destination/'tables/main.tex').write_text(main_comparison(tsv(exported['main-results.tsv'])),encoding='utf-8')
    manifest={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'build_job':build_id,
              'parent_manifest_sha256':PARENT_MANIFEST_SHA,'parent_build_job':'4580',
              'parent_archive_sha256':sha(parent_archive),'models_refitted':False,
              'scope':{'main_datasets':list(DATASETS),'islet_methods':['GPGA']},
              'main_display_selection':selection,'figure_audit':chart_audit,'data_lineage':lineage,
              'source_data':{name:{'size':len(raw),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in exported.items()}}
    if args.figure_parent:
        manifest['figure_parent']={'manifest_sha256':args.figure_parent_sha,
                                  'build_job':figure_manifest['job_id'],
                                  'source_commit':figure_manifest['source_commit']}
    (destination/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    from check_iclr_revision import check_sources, check_data, check_pdf
    source_audit=check_sources(destination)
    check_data(destination,parent_archive)
    subprocess.run([sys.executable,str(destination/'compile.py'),'--tex-bin',str(args.tex_bin)],check=True)
    audit=check_pdf(destination)
    (destination/'BUILD.md').write_text(
        '# Compiled ICLR revision\n\n'
        f'- [Article](draft.pdf): {audit["pages"]} pages including references and appendices.\n'
        f'- {source_audit["main_figures"]} main figures and one main comparison table; '
        f'{source_audit["total_figures"]} figures and {source_audit["total_tables"]} tables in total.\n'
        f'- Build: Slurm {build_id}; source `{os.environ["EMFM_JOB_SOURCE_COMMIT"]}`.\n'
        '- Four pdfLaTeX passes and one BibTeX pass succeeded. No overfull boxes,\n'
        '  unresolved references/citations or missing glyphs. Twelve named appendix\n'
        '  targets were verified against actual PDF GoTo actions and target headings.\n'
        '- Numerical exports were compared with their sealed original records.\n'
        '  All page previews were rendered for visual review.\n'
        '- [Evidence and data hashes](evidence-manifest.json); [source data](source-data.zip).\n\n'
        'The immutable publication parent is Slurm 4580. This revision changes\n'
        'presentation and dataset/application scope without refitting estimators.\n'
        'Final visual-review evidence is recorded separately after inspection.\n',encoding='utf-8')
    import fitz
    document=fitz.open(destination/'draft.pdf')
    previews=args.output/'preview';previews.mkdir()
    for number,page in enumerate(document,1):
        page.get_pixmap(dpi=90).save(previews/f'page-{number:02d}.png')
    from PIL import Image, ImageDraw
    for start in range(0,len(document),6):
        sheet=Image.new('RGB',(1035,1515),'#c8c8c8')
        draw=ImageDraw.Draw(sheet)
        for offset,number in enumerate(range(start+1,min(start+7,len(document)+1))):
            with Image.open(previews/f'page-{number:02d}.png') as page_image:
                page_image.thumbnail((335,715))
                x=(offset%3)*345+(345-page_image.width)//2
                y=(offset//3)*755+25
                sheet.paste(page_image,(x,y))
                draw.text(((offset%3)*345+8,(offset//3)*755+7),'Page '+str(number),fill='black')
        sheet.save(previews/f'contact-{start//6+1:02d}.jpg',quality=88)
    for name in ['learning','learning-additional','function']:
        with fitz.open(figures/(name+'.pdf')) as doc:
            doc[0].get_pixmap(dpi=180).save(previews/(name+'.png'))
    (args.output/'page-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    artifacts={str(f.relative_to(args.output)):{'size':f.stat().st_size,'sha256':sha(f)} for f in args.output.rglob('*') if f.is_file()}
    (args.output/'completed.json').write_text(json.dumps({'complete':True,'job_id':build_id,
        'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'parent_manifest_sha256':PARENT_MANIFEST_SHA,
        'artifacts':artifacts},indent=2)+'\n')
    print('COMPLETE',args.output, 'pages',len(document))


if __name__=='__main__':
    main()
