"""Standalone vector figure drafts; every error axis uses an absolute metric."""
import csv
import json
from pathlib import Path
import textwrap
import numpy as np


def render(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    output=Path(output);data=output/'data';figdir=output/'figures';figdir.mkdir()
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                        'pdf.fonttype':42,'svg.fonttype':'none'})
    labels={'shared_count4':'GPGA','shared_count_random4':'Random M4','raw_free':'One program',
        'emixed-rna':'EMixed-RNA','dwls-author-python':'DWLS pooled','dwls-mean-cpm':'DWLS mean CPM',
        'rna-sieve':'RNA-Sieve','blend-default-full-rna':'BLEND default','blend-emmap-full-rna':'BLEND EM-MAP',
        'DSSC-paper-pcc':'DSSC','dssc-paper-pcc':'DSSC','bayesprism-full-rna':'BayesPrism',
        'state-se600m-frozen':'State 600M','geneformer-cancer-frozen':'Geneformer 104M'}
    def read(name):
        with (data/(name+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t'))
    def label(s):return labels.get(s,s)
    palette={'shared_count4':'#007f86','emixed-rna':'#d58c35',
             'blend-default-full-rna':'#6d65a8','blend-emmap-full-rna':'#a39bc9',
             'DSSC-paper-pcc':'#c55e35'}
    figures=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight')
        fig.savefig(figdir/(name+'.svg'),bbox_inches='tight');figures.append((fig,name))
    source=read('source-NLL');groups=read('grouping-controls');capacity=read('capacity')
    random=json.loads((data/'random-points.json').read_text())
    fig,axes=plt.subplots(3,3,figsize=(12,9))
    for ax,d in zip(axes[0,:2],['kang','baron']):
        rows=[r for r in source if r['dataset']==d]
        bars=ax.bar(range(len(rows)),[float(r['NLL_per_RNA']) for r in rows],width=.65,
                    color=['#007f86',*['#c7d3d3']*(len(rows)-1)])
        ax.bar_label(bars,fmt='%.6f',padding=3,fontsize=6.5)
        ax.set_ylim(0,max(float(r['NLL_per_RNA']) for r in rows)*1.15)
        ax.set_xticks(range(len(rows)),[r['grouping'] for r in rows],rotation=28,ha='right')
        ax.set(title=d+' / held-out sources',ylabel='NLL per RNA (absolute)')
    axes[0,2].axis('off');axes[0,2].text(0,1,'Reference source halves are exchanged.\n\nRandom bar: median of five seeds.\nDots: all five seeds; whisker: min-max.\n\nM4 is the common primary setting.\nAbsolute NLL and RMSE; no normalization.',va='top',wrap=True)
    main=read('main-results')
    for j,d in enumerate(['gse220605','baron','kang']):
        ax=axes[1,j];vals=[float(next(r['RMSE_x100'] for r in main if r['method']=='GPGA' and r['dataset']==d))]
        vals += [float(next(r['RMSE_x100'] for r in groups if r['dataset']==d and r['grouping']==g)) for g in ['common-log','type-log']]
        rr=[r for r in random if r['dataset']==d and r['M']==4 and r['method']=='random' and not r['anchor']]
        if len(rr)!=5 or any(r['RMSE'] is None for r in rr):raise ValueError('All five original random seed scores required')
        seed_values=np.asarray([r['RMSE']*100 for r in rr]);median=float(np.median(seed_values))
        bars=ax.bar(range(4),[*vals,median],width=.65,color=['#007f86','#c7d3d3','#c7d3d3','#d8b48b'])
        ax.bar_label(bars,labels=[*[f'{v:.2f}' for v in vals],''],padding=4,fontsize=7)
        ax.annotate(f'{median:.2f}',(3,seed_values.max()),xytext=(0,6),textcoords='offset points',ha='center',fontsize=7)
        ax.errorbar(3,median,yerr=[[median-seed_values.min()],[seed_values.max()-median]],fmt='none',color='#825b31',capsize=3,lw=1)
        ax.scatter(3+np.linspace(-.12,.12,len(rr)),seed_values,color='#825b31',s=16,zorder=3)
        ax.set_ylim(0,max([*vals,*seed_values])*1.18)
        ax.set_xticks(range(4),['Count','Common log','Type log','Random'],rotation=28,ha='right')
        ax.set(title=d+' / grouping',ylabel='RMSE x 100')
        ax=axes[2,j];rows=[r for r in capacity if r['dataset']==d]
        ax.plot([int(r['M']) for r in rows],[float(r['RMSE_x100']) for r in rows],'o-',color='#007f86')
        ax.axvline(4,ls=':',color='.4');ax.set(xscale='log',xticks=[1,2,4,8,16],xticklabels=['1','2','4','8','16'],title=d+' / capacity',xlabel='Programs M',ylabel='RMSE x 100')
    save(fig,'program-learning-and-ablation')
    rows=read('state-absolute-curves');methods=list(dict.fromkeys(r['method'] for r in rows))
    fig,axes=plt.subplots(1,2,figsize=(11,4.1))
    selected=[m for m in methods if not ('DSSC' in m and m!='DSSC-paper-pcc') and not ('dssc' in m and m!='dssc-paper-pcc')]
    for m in selected:
        rr=sorted([r for r in rows if r['method']==m],key=lambda r:float(r['strength']))
        for ax,field in zip(axes,['RMSE_x100','L1_drift']):ax.plot([float(r['strength']) for r in rr],[float(r[field]) for r in rr],'o-',label=label(m),ms=3,lw=1)
    axes[0].set(xlabel='Stimulated RNA share',ylabel='RMSE x 100');axes[1].set(xlabel='Stimulated RNA share',ylabel='L1 prediction drift (absolute)')
    axes[1].legend(loc='center left',bbox_to_anchor=(1, .5),fontsize=7)
    fig.suptitle('8 donors; 5 noise draws per donor/state. DSSC native cohort: 25 unlabeled queries/donor.',fontsize=9)
    save(fig,'measured-state-mixtures')
    allocation=read('source_response');enrichment=read('enrichment_all');first=[r for r in allocation if r['case_id']=='101|ctrl']
    cols=list(dict.fromkeys((r['type'],r['source_donor']) for r in first));programs=sorted({r['program'] for r in first})
    matrix=np.array([[float(next(r['log2_relative_allocation'] for r in first if r['program']==p and (r['type'],r['source_donor'])==c)) for c in cols] for p in programs])
    fig,axes=plt.subplots(3,1,figsize=(12,11),gridspec_kw={'height_ratios':[1,1.5,1.6]})
    ax=axes[0];limit=max(abs(matrix.min()),abs(matrix.max()));im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
    ax.set_yticks(range(len(programs)),programs);ax.set_xticks(range(len(cols)),[a+' / '+b for a,b in cols],rotation=90,fontsize=5)
    ax.set(title='a  First original case: Kang 101 control',ylabel='Local program');fig.colorbar(im,ax=ax,label='log2 relative source allocation',fraction=.02)
    first=[r for r in enrichment if r['case_id']=='101|ctrl'];terms=list(dict.fromkeys(r['term'] for r in sorted(first,key=lambda r:float(r['q_ORA']))))[:12]
    ax=axes[1];xx=[];yy=[];ss=[];cc=[];edge=[]
    for r in first:
        if r['term'] not in terms:continue
        xx.append(terms.index(r['term']));yy.append(programs.index(r['program']));ss.append(10+8*int(r['hits']))
        cc.append(-np.log10(max(float(r['q_ORA']),1e-12)));edge.append('black' if float(r['q_ORA'])<=.05 and float(r['q_expression_matched'])<=.05 else 'none')
    im=ax.scatter(xx,yy,s=ss,c=cc,cmap='viridis',edgecolors=edge,linewidths=.8)
    ax.set_xticks(range(len(terms)),['\n'.join(textwrap.wrap(t,27)) for t in terms],rotation=35,ha='right',fontsize=6);ax.set_yticks(range(len(programs)),programs)
    ax.set(title='b  Joint GO BP / Reactome / KEGG family; black outline: both q <= 0.05',ylabel='Local program');fig.colorbar(im,ax=ax,label='-log10 ORA q',fraction=.02)
    terms=['cytoplasmic translation (GO:0002181)','innate immune response (GO:0045087)','response to interferon-beta (GO:0035456)','leukocyte chemotaxis (GO:0030595)']
    contexts=list(dict.fromkeys(r['case_id'] for r in enrichment));matrix=np.zeros((len(terms),len(contexts)))
    tested=np.zeros_like(matrix,dtype=bool)
    for r in enrichment:
        if r['term'] in terms:
            i,j=terms.index(r['term']),contexts.index(r['case_id']);tested[i,j]=True
            matrix[i,j]=max(matrix[i,j],float(float(r['q_ORA'])<=.05 and float(r['q_expression_matched'])<=.05))
    ax=axes[2];im=ax.imshow(np.ma.masked_where(~tested,matrix),aspect='auto',vmin=0,vmax=1,cmap='Blues')
    ax.set_yticks(range(len(terms)),['\n'.join(textwrap.wrap(t,38)) for t in terms],fontsize=7);ax.set_xticks(range(len(contexts)),contexts,rotation=70,ha='right',fontsize=7)
    ax.set(title='c  Descriptive recurrence: any local program passes both q thresholds',xlabel='Original donor | condition (white masked: term not eligible)')
    save(fig,'functional-organization')
    rows=read('efficiency-matched-DSSC');fig,axes=plt.subplots(1,2,figsize=(10,4))
    for j,d in enumerate(['gse220605','baron','kang']):
        for method,offset,color in [('GPGA',-.18,'#007f86'),('DSSC',.18,'#c55e35')]:
            r=next(r for r in rows if r['dataset']==d and r['method']==method)
            for ax,mean,sd in zip(axes,['cold_mean_seconds','conditional_query_mean_seconds'],['cold_sd_seconds','conditional_query_sd_seconds']):
                bars=ax.bar(j+offset,float(r[mean]),width=.32,yerr=float(r[sd]),color=color,
                            label=method if j==0 else None,capsize=2,log=True,error_kw={'lw':.8})
                ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=7)
    for ax,title in zip(axes,['Cold complete pipeline: 3 fresh processes','Conditional whole-batch refit: 5 repetitions']):
        ax.set(yscale='log',ylabel='Time (s; log scale)',title=title,xticks=range(3),xticklabels=['GSE220605','Baron','Kang']);ax.legend();ax.margins(y=.2)
    fig.suptitle('Same exclusive 12 CPU / 48 GiB allocation; original pipeline panels and batches',fontsize=9);save(fig,'matched-efficiency')
    rows=read('per-type-errors');methods=list(dict.fromkeys(r['method'] for r in rows))
    fig,axes=plt.subplots(4,1,figsize=(12,12))
    for ax,d in zip(axes,['gse220605','baron','kang','cellbench']):
        names=list(dict.fromkeys(r['type'] for r in rows if r['dataset']==d));matrix=np.array([[float(next(r['RMSE_x100'] for r in rows if r['dataset']==d and r['type']==t and r['method']==m)) for t in names] for m in methods])
        im=ax.imshow(matrix,aspect='auto',cmap='magma_r');ax.set_yticks(range(len(methods)),[label(m) for m in methods],fontsize=7);ax.set_xticks(range(len(names)),names,fontsize=7);ax.set_title(d)
        fig.colorbar(im,ax=ax,label='Type RMSE x 100',fraction=.02)
    save(fig,'appendix-type-errors')
    rows=read('prediction-scatter')
    for d in ['gse220605','baron','kang','cellbench']:
        fig,axes=plt.subplots(3,4,figsize=(12,9))
        for ax,m in zip(axes.flat,methods):
            rr=[r for r in rows if r['dataset']==d and r['method']==m]
            ax.scatter([float(r['truth']) for r in rr],[float(r['prediction']) for r in rr],s=5,alpha=.35)
            ax.plot([0,1],[0,1],color='.6',lw=.7);ax.set(xlim=(0,1),ylim=(0,1),title=label(m),xlabel='Original truth',ylabel='Prediction')
        for ax in list(axes.flat)[len(methods):]:ax.axis('off')
        fig.suptitle(d+' / all original query-type points; repeated libraries retain original folds',fontsize=10);save(fig,'appendix-scatter-'+d)
    rows=read('reference-absolute-errors');fig,axes=plt.subplots(2,2,figsize=(12,7))
    for j,d in enumerate(['kang','baron']):
        for i,scope in enumerate(['fixed_original_queries','whole_cohort_deletion']):
            ax=axes[i,j];rr=[r for r in rows if r['dataset']==d and r['scope']==scope];donors=list(dict.fromkeys(r['omitted'] for r in rr))
            comparison=list(dict.fromkeys(r['method'] for r in rr));width=.8/len(comparison)
            for index,m in enumerate(comparison):
                rs=[r for r in rr if r['method']==m]
                positions=np.asarray([donors.index(r['omitted']) for r in rs],float)+(index-(len(comparison)-1)/2)*width
                ax.bar(positions,[float(r['RMSE'])*100 for r in rs],width=width*.9,label=label(m),color=palette[m])
            ax.set(title=d+' / '+scope,ylabel='RMSE x 100',xticks=range(len(donors)),xticklabels=donors,xlabel='Omitted reference donor')
            ax.set_ylim(bottom=0)
            if i==0 and j==1:ax.legend(fontsize=7,bbox_to_anchor=(1,.5),loc='center left')
    save(fig,'appendix-reference-deletion')
    with PdfPages(output/'figure-gallery.pdf') as pdf:
        for fig,_ in figures:pdf.savefig(fig,bbox_inches='tight')
    for fig,_ in figures:plt.close(fig)
