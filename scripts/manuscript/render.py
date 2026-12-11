"""Render adopted manuscript evidence in two reproducible vector styles."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import textwrap

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FuncFormatter

COLORS = {'CSPA':'#007F86', 'EMixed-RNA':'#D58C35', 'DWLS pooled':'#6D65A8',
          'RNA-Sieve':'#CC6677', 'Kang':'#007F86', 'Baron':'#C55E35'}
DATASETS = ['Kang','Baron','CellBench','GSE220605']


def method_display_name(fig, name='CSPA'):
    """Rename visible labels while retaining the frozen evidence and plotting data."""
    if name not in ['CSPA', 'GPGA']:
        raise ValueError('Unsupported manuscript method name')
    if name == 'CSPA':
        return
    for ax in fig.axes:
        for axis in [ax.xaxis, ax.yaxis]:
            for level in ['major', 'minor']:
                formatter = getattr(axis, 'get_' + level + '_formatter')()
                if isinstance(formatter, FixedFormatter):
                    labels = [str(label).replace('CSPA', name) for label in formatter.seq]
                    getattr(axis, 'set_' + level + '_formatter')(FixedFormatter(labels))
                elif isinstance(formatter, FuncFormatter):
                    renamed = FuncFormatter(lambda value, pos, original=formatter:
                                            str(original(value, pos)).replace('CSPA', name))
                    getattr(axis, 'set_' + level + '_formatter')(renamed)
    for artist in fig.findobj(match=Text):
        artist.set_text(artist.get_text().replace('CSPA', name))


def validate(e):
    if e.get('schema') != 'cspa-manuscript-v1' or e['datasets'] != DATASETS:
        raise ValueError('Exact original dataset order required')
    ids=[x[1] for x in e['main']]
    a=np.array([x[2] for x in e['main']],float)
    if len(ids)!=len(set(ids)) or ids[0]!='shared_count4' or a.shape!=(len(ids),4) or not np.isfinite(a).all() or (a<=0).any():
        raise ValueError('Unique complete original accuracy rows required')
    seen=set()
    for r in e['efficiency']:
        key=(r['method'],r['dataset'])
        if key in seen:raise ValueError('Duplicate timing method/workload')
        seen.add(key)
        if r['complete']:
            fields=['cold_full_pipeline_seconds_median','warm_query_seconds_median','warm_serial_queries_per_second','sampled_process_tree_peak_RSS_bytes']
            if any(not np.isfinite(r[f]) or r[f]<=0 for f in fields):
                raise ValueError('Complete timing rows require positive measured values')
    if len(seen)!=44 or sum(x['complete'] for x in e['efficiency'])!=43:
        raise ValueError('Preserve original 43/44 timing coverage')
    for m in {r['method'] for r in e['state_curves']}:
        rows=[r for r in e['state_curves'] if r['method']==m]
        if sorted(r['strength'] for r in rows)!=[0,.25,.5,.75,1] or any(r['qualified_queries']!=40 for r in rows):
            raise ValueError('Complete original state curve required')
    return e


def load_biology(e,storage):
    pin=e['raw_biology'];root=Path(storage)/pin['directory']
    manifest=root/'completed.json'
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=pin['manifest_sha256']:
        raise ValueError('Biology producer manifest changed')
    tables={}
    for name,record in pin['files'].items():
        raw=(root/name).read_bytes()
        if len(raw)!=record['size'] or hashlib.sha256(raw).hexdigest()!=record['sha256']:
            raise ValueError('Biology input size/SHA mismatch: '+name)
        tables[name]=list(csv.DictReader(raw.decode('utf-8-sig').splitlines(),delimiter='\t'))
    return tables


def theme(style):
    serif=style=='icml'
    plt.rcParams.update({'font.family':'serif' if serif else 'sans-serif',
        'font.serif':['STIXGeneral','DejaVu Serif'], 'font.sans-serif':['DejaVu Sans'],
        'mathtext.fontset':'stix' if serif else 'dejavusans',
        'font.size':8, 'axes.labelsize':8, 'axes.titlesize':9,
        'xtick.labelsize':7, 'ytick.labelsize':7, 'legend.fontsize':7,
        'axes.linewidth':.8 if serif else .6, 'lines.linewidth':1.6 if serif else 1.15,
        'lines.markersize':4, 'pdf.fonttype':42,'ps.fonttype':42,
        'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,
        'xtick.major.width':.6,'ytick.major.width':.6,'svg.fonttype':'none'})


def letter(ax,label,title):
    ax.text(-.12,1.06,label,transform=ax.transAxes,fontweight='bold',fontsize=11,va='bottom')
    ax.set_title(title,loc='left',pad=9)


def error_ratio_norm():
    return TwoSlopeNorm(vmin=-.2,vcenter=0,vmax=3.)


def save(fig,out,name,gallery):
    fig.canvas.draw()
    for ext in ['pdf','svg']:
        fig.savefig(out/(name+'.'+ext),bbox_inches='tight',pad_inches=.07)
    gallery.savefig(fig,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)


def overview():
    fig=plt.figure(figsize=(7.1,4.45))
    ax=fig.add_axes([.015,.02,.97,.96]);ax.set(xlim=(0,100),ylim=(0,62));ax.axis('off')
    boxes=[(1,35,45,25,'a','Multi-source reference'),(53,35,46,25,'b','Learn count-supported groups'),
           (1,1,61,27,'c','Condition bulk inference on group totals'),(70,1,29,27,'d','RNA contributions')]
    for x,y,w,h,l,t in boxes:
        ax.add_patch(Rectangle((x,y),w,h,facecolor='#F8F9FA',edgecolor='#BAC4CA',lw=.6))
        ax.text(x+1.4,y+h-2,l,fontweight='bold',fontsize=11)
        ax.text(x+5,y+h-2.1,t,fontsize=8.8,fontweight='bold')
    for typ,x in enumerate([5,14,23]):
        for g in range(8):
            for d in range(3):
                val=((g+2*d+3*typ)%7)/7
                ax.add_patch(Rectangle((x+2.2*d,39+1.7*g),2.,1.5,facecolor=plt.cm.Blues(.15+.75*val),lw=0))
        ax.text(x+3.2,55,'Type '+str(typ+1),ha='center',fontsize=7)
        ax.text(x+3.2,37,'Sources',ha='center',fontsize=6.3)
    ax.text(2.8,47,'Genes',rotation=90,fontsize=6.5,va='center')
    ax.text(32,48,'Counts $X_{gkd}$\n\nExposure $E_{kd}$',fontsize=8,va='center')
    ax.text(56,51,r'$X_{gk\cdot}\mid T_{gk},z_g=m\sim\mathrm{Mult}(T_{gk},\pi_{mk})$',fontsize=8.7)
    ax.text(56,46,r'E: posterior membership $R_{gm}$',fontsize=8)
    ax.text(56,41,r'M: update $\pi_{mkd}$ and $\omega_m$',fontsize=8)
    program_colors=['#83B8BD','#E1AB6A','#A69FCB','#DA98A4']
    for g in range(8):
        ax.add_patch(Rectangle((92,38+1.9*g),3,1.72,facecolor=program_colors[g//2],lw=0))
    ax.text(56,36.7,r'Output: reference-only partition $\hat z_g$',fontsize=7.5)
    ax.text(5,22,r'Reference $\mu_g(u)$',fontsize=7.6)
    ax.text(27,22,r'Query $f_g$',fontsize=7.6)
    ax.text(47,22,'Amplitude',fontsize=7.6)
    mu=np.array([.05,.10,.12,.08,.16,.14,.20,.15])
    response=mu*np.repeat([.6,1.5,.8,1.3],2);response/=response.sum()
    for g in range(8):
        y=20-1.55*g;color=program_colors[g//2]
        ax.add_patch(Rectangle((5,y),70*mu[g],1.1,facecolor=color,edgecolor='none'))
        ax.add_patch(Rectangle((27,y),70*response[g],1.1,facecolor=color,edgecolor='none'))
        if g%2==0:ax.text(50,y-.4,r'$a_'+str(g//2+1)+'$',ha='center',va='center',fontsize=8)
    ax.text(5,6.4,r'Profile $\hat a_m=F_m/b_m(u)$',fontsize=7.8)
    ax.text(5,3.5,'Estimate composition from within-group contrasts',fontsize=7.5)
    x0=74
    for i,(h,c) in enumerate(zip([8,12,6],['#007F86','#D58C35','#6D65A8'])):
        ax.add_patch(Rectangle((x0+7*i,11),4.2,h,facecolor=c,lw=0))
        ax.text(x0+2.1+7*i,9,'T'+str(i+1),ha='center',fontsize=7)
    ax.text(73,6.8,r'$q_k=\sum_{c:k(c)=k}u_cZ_c$',fontsize=9)
    ax.text(73,2.8,r'Adapted yield: $Z_c=\sum_m a_mB_{mc}$',fontsize=7)
    for a,b in [((46,47),(53,47)),((76,35),(48,28)),((62,14),(70,14))]:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=.9,color='#59666D'))
    return fig


def accuracy(e):
    fig=plt.figure(figsize=(7.1,5.55));gs=fig.add_gridspec(2,2,width_ratios=[1.18,1],hspace=.7,wspace=.65)
    ax=fig.add_subplot(gs[0,0]);a=np.array([x[2] for x in e['main']]);ratio=a/a[0]
    im=ax.imshow(np.log2(ratio),cmap='RdBu_r',norm=error_ratio_norm(),aspect='auto')
    ax.set_yticks(range(len(a)),[x[0].replace('Geneformer cancer frozen','Geneformer 104M') for x in e['main']],fontsize=6.5)
    ax.set_xticks(range(4),['Kang','Baron','CellBench','GSE220605'],rotation=25,ha='right')
    for y in range(len(a)):
        for x in range(4):ax.text(x,y,f'{ratio[y,x]:.2f}',ha='center',va='center',fontsize=6.1,color='white' if np.log2(ratio[y,x])>2.1 else '#17212B')
    cb=fig.colorbar(im,ax=ax,shrink=.8,pad=.025);cb.set_label(r'$\log_2$(RMSE / CSPA)',fontsize=7)
    letter(ax,'a','Four fixed benchmarks')
    ax=fig.add_subplot(gs[0,1]);labels=e['source_prediction']['labels'];x=np.arange(5)
    # Centered differences preserve the actual NLL scale without obscuring small gaps.
    for d,key in [('Kang','kang'),('Baron','baron')]:
        v=np.array(e['source_prediction'][key]);ax.plot(x,v-v[0],marker='o' if d=='Kang' else 's',color=COLORS[d],label=d)
    ax.set_xticks(x,labels,rotation=35,ha='right');ax.set_ylabel('NLL/read above count groups')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);letter(ax,'b','Disjoint source prediction')
    ax=fig.add_subplot(gs[1,0]);learned=a[0];random=np.array(e['random_range']);x=np.arange(4)
    ax.errorbar(x,random[:,1]/learned,yerr=np.array([(random[:,1]-random[:,0])/learned,(random[:,2]-random[:,1])/learned]),fmt='o',color='#84939B',capsize=3,label='Random median and range')
    ax.scatter(x,np.ones(4),color=COLORS['CSPA'],marker='D',zorder=3,label='Learned groups')
    ax.axhline(1,color='#007F86',lw=.7,alpha=.35);ax.set_xticks(x,DATASETS,rotation=20,ha='right');ax.set_ylabel('RMSE / learned-group RMSE')
    ax.legend(frameon=False,fontsize=6.5,loc='upper right');letter(ax,'c','Five size-matched random controls')
    ax=fig.add_subplot(gs[1,1]);grid=e['capacity'];base=np.array(grid[0][1]);marks=['o','s','^','D'];cs=['#007F86','#C55E35','#6D65A8','#59666D']
    for k,d in enumerate(DATASETS):
        vals=np.array([np.nan if r[1][k] is None else r[1][k]/base[k] for r in grid]);ax.plot(range(5),vals,marker=marks[k],color=cs[k],label=d)
    ax.text(3,1.01,'5/8',color=cs[2],ha='center',fontsize=6.5);ax.text(4,1.01,'4/8',color=cs[2],ha='center',fontsize=6.5)
    ax.set_xticks(range(5),['1','2','4','8','16']);ax.set_xlabel('Programs M');ax.set_ylabel('RMSE / M = 1');letter(ax,'d','Adaptation capacity')
    handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,frameon=False,fontsize=6.3,ncol=4,loc='lower right',bbox_to_anchor=(.99,0))
    fig.subplots_adjust(left=.19,right=.97,bottom=.13,top=.94)
    return fig


def biology(e,tables):
    source=[r for r in tables['source_response.tsv'] if r['dataset']=='kang' and r['case_id']=='101|ctrl']
    types=list(dict.fromkeys(r['type'] for r in source));donors=list(dict.fromkeys(r['source_donor'] for r in source));cols=[(t,d) for t in types for d in donors]
    mat=np.full((4,len(cols)),np.nan)
    for r in source:mat[int(r['program']),cols.index((r['type'],r['source_donor']))]=float(r['log2_relative_allocation'])
    if not np.isfinite(mat).all():raise ValueError('Complete original 4x42 source grid required')
    terms=[r for r in tables['enrichment_all.tsv'] if r['dataset']=='kang' and r['case_id']=='101|ctrl']
    ranked=sorted(set(r['term'] for r in terms),key=lambda t:(min(float(r['q_ORA']) for r in terms if r['term']==t),t))[:8]
    fig=plt.figure(figsize=(7.1,5.9))
    ax=fig.add_axes([.085,.735,.845,.175]);im=ax.imshow(mat,cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
    ax.set_yticks(range(4),['P1 (245)','P2 (78)','P3 (406)','P4 (5)']);ax.set_xticks(range(len(cols)),[d for t,d in cols],rotation=90,fontsize=5.5)
    for i,t in enumerate(types):
        if i:ax.axvline(i*len(donors)-.5,color='white',lw=1.5)
        ax.text((i+.5)*len(donors)-.5,-.82,t,ha='center',fontsize=6.2)
    cb=fig.colorbar(im,cax=fig.add_axes([.946,.735,.012,.175]),extend='both');cb.set_label(r'$\log_2(\pi/b)$',fontsize=7)
    ax.text(-.07,1.28,'a',transform=ax.transAxes,fontweight='bold',fontsize=11)
    ax.set_title('Count-supported source patterns: donor 101 control',loc='left',pad=27)
    ax=fig.add_axes([.34,.11,.25,.49])
    for r in terms:
        if r['term'] in ranked:
            x=int(r['program']);y=ranked.index(r['term']);q=float(r['q_ORA']);matched=float(r['q_expression_matched'])
            v=min(-np.log10(max(q,1e-100)),15)
            ax.scatter(x,y,s=12+v*5,c=[v],cmap='YlGnBu',vmin=0,vmax=15,edgecolors='#87959A',linewidths=.25)
            if q<=.05 and matched<=.05:ax.scatter(x,y,s=10,marker='+',color='#AD3145',linewidths=.9)
    ax.set_yticks(range(8),['\n'.join(textwrap.wrap(t,34)) for t in ranked],fontsize=6.4)
    ax.set_xticks(range(4),['P1','P2','P3','P4']);ax.set_xlim(-.6,3.6);ax.set_ylim(7.7,-.7);ax.set_xlabel('Program; + matched q <= 0.05',fontsize=7)
    letter(ax,'b','Functional enrichment')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,15),cmap='YlGnBu'),cax=fig.add_axes([.618,.19,.012,.32]));cb.set_label(r'$-\log_{10}q_{\mathrm{ORA}}$ (capped at 15)',fontsize=6.5)
    ax=fig.add_axes([.80,.325,.14,.275]);case=list(dict.fromkeys((r['dataset'],r['case_id']) for r in e['functional_coverage']));ordinary=[];both=[]
    for d,c in case:
        rows=[r for r in e['functional_coverage'] if r['dataset']==d and r['case_id']==c]
        ordinary.append(sum(int(r['ORA_q_le_005']) for r in rows));both.append(sum(int(r['both_q_le_005']) for r in rows))
    support=np.column_stack([np.array(ordinary)>0,np.array(both)>0])
    ax.imshow(support,aspect='auto',cmap=ListedColormap(['#DFE5E7','#007F86']),vmin=0,vmax=1)
    labels=[]
    for d,c in case:
        donor,condition=c.split('|');labels.append(donor.replace('human','H')+(' C' if condition=='ctrl' else ' S' if condition=='stim' else ''))
    ax.set_yticks(range(20),labels,fontsize=5.2);ax.set_xticks([0,1],['ORA','Matched'],fontsize=6);ax.tick_params(length=0)
    ax.axhline(15.5,color='white',lw=1.5);letter(ax,'c','Functional support')
    ax=fig.add_axes([.72,.065,.25,.15]);ax.axis('off');letter(ax,'d','KEGG recurrence')
    table=ax.table(cellText=[['Ribosome','8/8','7/8'],['Chemokine','3/8','2/8']],colLabels=['Pathway','Ctrl','Stim.'],colWidths=[.56,.22,.22],bbox=[0,0,1,.95],cellLoc='center')
    table.auto_set_font_size(False);table.set_fontsize(6.6)
    for (r,c),cell in table.get_celld().items():cell.set_edgecolor('#C5CFD4');cell.set_linewidth(.4);cell.set_facecolor('#E5EEF0' if r==0 else 'white')
    return fig


def mechanism(e):
    fig,axs=plt.subplots(2,2,figsize=(7.1,4.9));aliases={'shared_count4':'CSPA','emixed-rna':'EMixed-RNA','dwls-author-python':'DWLS pooled','rna-sieve':'RNA-Sieve'}
    for (method,label),mark in zip(aliases.items(),['D','o','s','^']):
        r=sorted([r for r in e['state_curves'] if r['method']==method],key=lambda r:r['strength'])
        d=sorted([r for r in e['state_drift'] if r['method']==method],key=lambda r:r['strength'])
        axs[0,0].plot([x['strength'] for x in r],[x['RMSE'] for x in r],marker=mark,color=COLORS[label],label=label)
        axs[0,1].plot([x['strength'] for x in d],[x['donor_macro_L1_drift'] for x in d],marker=mark,color=COLORS[label],label=label)
    for ax in axs[0]:ax.set_xlabel('Stimulated-state RNA share');ax.set_xticks([0,.25,.5,.75,1]);ax.grid(alpha=.15)
    axs[0,0].set_ylabel('Composition RMSE');axs[0,0].legend(frameon=False,fontsize=6.6);axs[0,1].set_ylabel('False composition drift (L1)')
    letter(axs[0,0],'a','Measured state, fixed RNA truth');letter(axs[0,1],'b','State-induced composition drift')
    ax=axs[1,0]
    for y,d in enumerate(['Kang','Baron']):
        lo,hi=e['reference_ranges']['EMixed-RNA'][d];ax.plot([lo,hi],[y,y],lw=2,color=COLORS[d])
        pts=e['reference_points']['EMixed-RNA'][d];ax.scatter([r['delta'] for r in pts],y+np.linspace(-.14,.14,len(pts)),s=18,color=COLORS[d],edgecolors='white',linewidths=.3,zorder=4)
    ax.set_yticks([0,1],['Kang (8 deletions)','Baron (4 deletions)']);ax.set_ylim(-.6,1.6);ax.axvline(0,color='#8A969B',ls=':',lw=1);ax.set_xlabel('CSPA minus EMixed-RNA RMSE');letter(ax,'c','Refit every reference deletion')
    ax=axs[1,1]
    rows=[('BLEND default','Fixed queries'),('BLEND default','Reduced cohort'),('BLEND EM-MAP','Fixed queries'),('BLEND EM-MAP','Reduced cohort')]
    for y,(m,s) in enumerate(rows):
        lo,hi=e['reference_ranges'][m][s];c='#007F86' if s=='Fixed queries' else '#C55E35';ax.plot([lo,hi],[y,y],lw=1.5,color=c)
        pts=e['reference_points'][m][s];ax.scatter([r['delta'] for r in pts],y+np.linspace(-.15,.15,len(pts)),s=17,color=c,edgecolors='white',linewidths=.3,zorder=4)
    ax.set_yticks(range(4),['Default, fixed','Default, cohort','EM-MAP, fixed','EM-MAP, cohort'],fontsize=6.5);ax.set_ylim(3.7,-.7);ax.axvline(0,color='#8A969B',ls=':',lw=1);ax.set_xlabel('CSPA minus BLEND RMSE');letter(ax,'d','Kang: all eight identities')
    fig.subplots_adjust(left=.16,right=.98,bottom=.11,top=.92,wspace=.65,hspace=.65)
    return fig


def efficiency(e):
    chosen=[('shared_count4','CSPA'),('emixed-rna','EMixed-RNA'),('dwls-author-python','DWLS pooled'),('rna-sieve','RNA-Sieve'),('blend-default-full-rna','BLEND default'),('blend-emmap-full-rna','BLEND EM-MAP'),('bayesprism-full-rna','BayesPrism'),('state600m|frozen','State 600M'),('geneformer-cancer104m|frozen','Geneformer 104M')]
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.4));fields=['cold_full_pipeline_seconds_median','warm_query_seconds_median','sampled_process_tree_peak_RSS_bytes','warm_serial_queries_per_second'];titles=['Cold start (s)','Resident query (s)','Peak CPU RSS (MiB)','Resident throughput (queries/s)']
    for ax,field,title,l in zip(axs.ravel(),fields,titles,'abcd'):
        for d,mark,shift in [('kang','o',-.12),('baron','s',.12)]:
            vals=[]
            for key,label in chosen:
                r=next(r for r in e['efficiency'] if r['dataset']==d and r['method']==key)
                if not r['complete']:raise ValueError('Selected timing group must be complete')
                vals.append(r[field]/(1024**2 if 'RSS' in field else 1))
            ax.scatter(vals,np.arange(len(vals))+shift,s=22,marker=mark,color=COLORS[d.title()],label=d.title(),zorder=3)
        ax.set_xscale('log');ax.set_yticks(range(len(chosen)),[r[1] for r in chosen],fontsize=7);ax.invert_yaxis();ax.grid(axis='x',alpha=.18);ax.set_xlabel(title);letter(ax,l,title)
    axs[0,0].legend(frameon=False,fontsize=7,loc='upper right');fig.subplots_adjust(left=.19,right=.98,top=.92,bottom=.10,wspace=.65,hspace=.5)
    return fig


def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--storage-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--layout',choices=['original','aligned'],default='original')
    p.add_argument('--method-name',choices=['CSPA','GPGA'],default='CSPA');a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real evidence rendering requires Slurm')
    if not a.evidence.is_absolute():a.evidence=Path(__file__).resolve().parents[2]/a.evidence
    if a.output.exists():raise ValueError('Fresh figure output required')
    e=validate(json.loads(a.evidence.read_text(encoding='utf-8')));tables=load_biology(e,a.storage_root);a.output.mkdir(parents=True)
    for style in ['nature','icml']:
        theme(style);out=a.output/style;out.mkdir()
        entries=[('figure1-overview',lambda:overview()),('figure2-accuracy',lambda:accuracy(e)),('figure3-biology',lambda:biology(e,tables)),('figure4-state-sensitivity',lambda:mechanism(e)),('figure5-efficiency',lambda:efficiency(e))]
        if a.layout=='aligned':
            import sys
            from aligned import figures
            entries=figures(e,tables,sys.modules[__name__])
        with PdfPages(a.output/(style+'-figure-gallery.pdf')) as gallery:
            for name,fn in entries:
                fig=fn()
                method_display_name(fig,a.method_name)
                if a.layout=='aligned':
                    from aligned import audit_layout
                    audit_layout(fig)
                save(fig,out,name,gallery)
    paths=[p for p in a.output.rglob('*') if p.is_file()]
    manifest={'source_commit':os.environ.get('EMFM_JOB_SOURCE_COMMIT') or os.popen('git rev-parse HEAD').read().strip(),'job_id':os.environ['SLURM_JOB_ID'],'evidence_sha256':hashlib.sha256(a.evidence.read_bytes()).hexdigest(),'styles':['nature','icml'],'scientific_models_refitted':False,'artifacts':{str(p.relative_to(a.output)):{'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}}
    manifest['layout']=a.layout
    manifest['method_display_name']=a.method_name
    (a.output/'completed.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print('TWO_STYLES_TEN_VECTOR_FIGURES_COMPLETE')


if __name__=='__main__':main()
