"""Render the full comparison or the biological-application presentation."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--storage-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--presentation',choices=['comparisons','applications'],default='comparisons')
    p.add_argument('--publication-evidence',type=Path,default=Path('docs/paper/english/applications-evidence.json'))
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Scientific figure generation requires Slurm')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from emfm.data.download import sha256_file
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'manuscript'))
    from render import theme
    out,storage=persistent_task_output(Path.cwd(),a.storage_root,'downstream-applications',a.run_id,
        estimated_output_bytes=16*2**20,scratch_bytes=64*2**20)
    root=a.storage_root/'runs/downstream-applications'
    def read(run):
        folder=root/run;done=json.loads((folder/'completed.json').read_text());assert done['complete']
        for name,item in done['artifacts'].items():
            q=folder/name;assert q.stat().st_size==item['size'] and sha256_file(q)==item['sha256']
        return {q.name:json.loads(q.read_text()) for q in folder.glob('*.json')},sha256_file(folder/'completed.json')
    blood,bh=read('blood-full-analysis-v1');core,ch=read('pancreas-core-analysis-v1')
    full,fh=read('pancreas-full-analysis-v2');robust,rh=read('primary-refit-uncertainty-v1')
    if a.presentation=='applications':
        from application_layout import render_applications
        publication=json.loads(a.publication_evidence.read_text(encoding='utf-8'))
        parents=render_applications(out,root,blood,core,publication,theme)
        artifacts={q.relative_to(out).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.rglob('*') if q.is_file()}
        (out/'completed.json').write_text(json.dumps({'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
            'job_id':os.environ['SLURM_JOB_ID'],'complete':True,'presentation':'biological-applications',
            'scientific_models_refitted':False,'styles':['nature','icml'],
            'evidence_summary_sha256':sha256_file(a.publication_evidence),
            'parents':{'blood':bh,'islet_core':ch,'islet_full':fh,'refit':rh,**parents},'artifacts':artifacts},indent=2))
        return
    c=core['application-results.json'];f=full['application-results.json'];b=blood['application-results.json']
    colors={'GPGA':'#007F86','EMixed-RNA':'#D58C35','Measured flow':'#5F6570'}
    methods=['GPGA','count-multi','count-pooled','NNLS-multi','EMixed-RNA']
    short=['GPGA','Count multi','Count pooled','NNLS multi','EMixed-RNA']
    sizes=[26,52,77];panels=[500,1000,2000]
    def title(ax,letter,text):
        ax.set_title(letter+'  '+text,loc='left',fontsize=8,fontweight='bold',pad=8)
    def point(ax,x,y,interval,color,**kw):
        ax.errorbar([x],[y],xerr=np.asarray([[x-interval[0]],[interval[1]-x]]),fmt='o',color=color,capsize=2,**kw)
    for style in ['nature','icml']:
        theme(style);folder=out/style;folder.mkdir()
        fig,axes=plt.subplots(1,3,figsize=(7.5,2.65),layout='constrained')
        ax=axes[0]
        for j,method in enumerate(methods):
            row=next(r for r in c if r['primary'] and r['method']==method)
            stat=row['spearman'];point(ax,stat['r'],j,stat['interval'],colors.get(method,'#838B99'),markersize=4)
        ax.set_yticks(range(5),short);ax.invert_yaxis();ax.axvline(0,color='.6',ls=':',lw=.7)
        ax.set_xlabel('Spearman correlation with HbA1c');ax.set_xlim(-.76,.05)
        title(ax,'a','Islet RNA contribution')
        ax=axes[1];values=np.empty((3,3))
        for j,panel in enumerate(panels):
            for i,n in enumerate(sizes):values[j,i]=next(r['spearman']['r'] for r in c if r['method']=='GPGA' and r['panel']==panel and r['n']==n)
        im=ax.imshow(values,cmap='Blues_r',vmin=-.65,vmax=0,aspect='auto')
        for (j,i),v in np.ndenumerate(values):ax.text(i,j,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if v<-.4 else 'black')
        ax.set_xticks(range(3),sizes);ax.set_yticks(range(3),panels);ax.set_xlabel('Independent subjects');ax.set_ylabel('Reference-selected genes')
        title(ax,'b','GPGA association across sizes')
        ax=axes[2]
        for j,rows in enumerate([c,f]):
            for offset,method in [(-.13,'GPGA'),(.13,'EMixed-RNA')]:
                stat=next(r['spearman'] for r in rows if r['primary'] and r['method']==method)
                point(ax,stat['r'],j+offset,stat['interval'],colors[method],label=method if j==0 else None,markersize=4)
        ax.set_yticks([0,1],['6 major types','14 original labels']);ax.invert_yaxis();ax.axvline(0,color='.6',ls=':',lw=.7)
        ax.set_xlabel('Spearman correlation with HbA1c');ax.set_xlim(-.76,.5);ax.legend(loc='upper left',bbox_to_anchor=(0,-.24),ncol=2,frameon=False,fontsize=6)
        title(ax,'c','Reference complexity')
        for ext in ['pdf','svg']:fig.savefig(folder/('islet-application.'+ext),bbox_inches='tight',pad_inches=.06)
        plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(7.5,2.65),layout='constrained')
        ax=axes[0];names=['NK cells','T cells','T cells CD8']
        for j,name in enumerate(names):
            row=next(r for r in b if r['primary'] and r['method']=='GPGA' and r['endpoint']==name)
            for offset,key,label in [(-.12,'measured_flow_age','Measured flow'),(.12,'OOF_flow_age','GPGA')]:
                stat=row[key];point(ax,stat['r'],j+offset,stat['interval'],colors[label],label=label if j==0 else None,markersize=4)
        ax.set_yticks(range(3),['NK','T','CD8 T']);ax.invert_yaxis();ax.axvline(0,color='.6',ls=':',lw=.7)
        ax.set_xlabel('Correlation with age');ax.set_xlim(-.6,.6);ax.legend(frameon=False,fontsize=6,loc='upper left',bbox_to_anchor=(0,-.24),ncol=2)
        title(ax,'a','Held-out immunophenotypes')
        ax=axes[1];values=np.empty((3,3));counts=[52,104,156]
        for j,panel in enumerate(panels):
            for i,n in enumerate(counts):
                row=next(r for r in blood['paired-flow-errors.json'] if r['panel']==panel and r['n']==n and r['control']=='EMixed-RNA')
                values[j,i]=row['RMSE_first']-row['RMSE_second']
        ax.imshow(values,cmap='RdBu_r',vmin=-.002,vmax=.002,aspect='auto')
        for (j,i),v in np.ndenumerate(values):ax.text(i,j,f'{v:+.4f}',ha='center',va='center',fontsize=7,color='white' if abs(v)>.0014 else 'black')
        ax.set_xticks(range(3),counts);ax.set_yticks(range(3),panels);ax.set_xlabel('Independent subjects');ax.set_ylabel('Reference-selected genes')
        title(ax,'b','RMSE: GPGA minus EMixed')
        ax=axes[2];rows=robust['blood-refit-bootstrap.json']['comparisons']
        for j,row in enumerate(rows):point(ax,row['MSE_difference_first_minus_second']*1000,j,np.asarray(row['interval'])*1000,'#007F86',markersize=4)
        ax.set_yticks(range(len(rows)),[{'count-pooled':'Count pooled','NNLS-multi':'NNLS multi','EMixed-RNA':'EMixed-RNA','training-mean':'Training mean'}[r['control']] for r in rows]);ax.invert_yaxis()
        ax.axvline(0,color='.6',ls=':',lw=.7);ax.set_xlabel(r'Paired MSE difference ($\times10^{-3}$)')
        title(ax,'c','Readout-refit bootstrap')
        for ext in ['pdf','svg']:fig.savefig(folder/('blood-application.'+ext),bbox_inches='tight',pad_inches=.06)
        plt.close(fig)
    artifacts={q.relative_to(out).as_posix():{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in out.rglob('*') if q.is_file()}
    (out/'completed.json').write_text(json.dumps({'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
        'job_id':os.environ['SLURM_JOB_ID'],'complete':True,'styles':['nature','icml'],
        'parents':{'blood':bh,'islet_core':ch,'islet_full':fh,'refit':rh},'artifacts':artifacts},indent=2))


if __name__=='__main__':main()
