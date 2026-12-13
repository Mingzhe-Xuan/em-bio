"""Publication-sized empirical figures from saved values only."""
from pathlib import Path
import csv,json,hashlib,textwrap
import numpy as np

LABELS={'shared_count4':'GPGA','shared_count_random4':'Random M4','raw_free':'One program',
 'emixed-rna':'EMixed-RNA','dwls-author-python':'DWLS pooled','dwls-mean-cpm':'DWLS mean CPM',
 'rna-sieve':'RNA-Sieve','blend-default-full-rna':'BLEND default','blend-emmap-full-rna':'BLEND EM-MAP',
 'DSSC-paper-pcc':'DSSC','dssc-paper-pcc':'DSSC','bayesprism-full-rna':'BayesPrism',
 'state-se600m-frozen':'State 600M','geneformer-cancer-frozen':'Geneformer 104M'}
NAMES={'gse220605':'GSE220605','baron':'Baron','kang':'Kang','cellbench':'CellBench'}
COLORS=['#007f86','#c55e35','#6b65a8','#d49b36','#4073ac','#92999e','#9e5a85','#64a18c','#b6a482']

def rows(data,name):
    with (data/(name+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t'))

def component_labels():
    root=Path(__file__).resolve().parents[2]
    files={'gse220605':'independent-cellmix-v1.json','cellbench':'cellbench-counts-pilot-v1.json'}
    return {(d,str(i)):name for d,f in files.items() for i,name in enumerate(json.loads((root/'configs'/f).read_text())['component_order'])}

def render(data,out,clinical):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.7,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
        'svg.fonttype':'none','lines.linewidth':1.15,'axes.linewidth':.6})
    out.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ['pdf','svg']:fig.savefig(out/(name+'.'+ext),bbox_inches='tight',pad_inches=.035)
        plt.close(fig)
    main=rows(data,'main-results');groups=rows(data,'grouping-controls');cap=rows(data,'capacity')
    random=json.loads((data/'random-points.json').read_text())
    def learning(ds,name):
        fig,ax=plt.subplots(2,len(ds),figsize=(5.5,3.3 if len(ds)>1 else 3.8),squeeze=False)
        for j,d in enumerate(ds):
            a=ax[0,j];vals=[float(next(r['RMSE_x100'] for r in main if r['method']=='GPGA' and r['dataset']==d))]
            vals +=[float(next(r['RMSE_x100'] for r in groups if r['dataset']==d and r['grouping']==g)) for g in ['common-log','type-log']]
            rr=[float(r['RMSE'])*100 for r in random if r['dataset']==d and r['M']==4 and r.get('RMSE') is not None]
            vals.append(float(np.median(rr)));a.bar(range(4),vals,color=[COLORS[0],'#96afb6','#c4ac8e','#a6a9b1'],width=.65)
            a.scatter(3+np.linspace(-.15,.15,len(rr)),rr,s=9,color='#343c47',zorder=4)
            a.errorbar(3,vals[-1],yerr=[[vals[-1]-min(rr)],[max(rr)-vals[-1]]],color='#343c47',capsize=2,lw=.7)
            a.set_xticks(range(4),['Count','Common','Type','Random'],rotation=28,ha='right');a.set_title(chr(97+j)+'  '+NAMES[d],loc='left')
            a.set_ylim(bottom=0);a.set_ylabel('RMSE ×100' if j==0 else '')
            a=ax[1,j];cr=[r for r in cap if r['dataset']==d];a.plot([int(r['M']) for r in cr],[float(r['RMSE_x100']) if r['RMSE_x100'] else np.nan for r in cr],'-o',color=COLORS[0],ms=3)
            a.set_xscale('log',base=2);a.set_xticks([1,2,4,8,16],['1','2','4','8','16']);a.set_xlabel('Programs M');a.set_ylabel('RMSE ×100' if j==0 else '');a.set_ylim(bottom=0);a.set_title(chr(97+len(ds)+j)+'  '+NAMES[d],loc='left')
            for r in cr:
                if not r['RMSE_x100']:a.text(int(r['M']),.06,'NA',transform=a.get_xaxis_transform(),ha='center',fontsize=7,color='.4')
        fig.tight_layout(pad=.7,h_pad=.9,w_pad=.8);save(fig,name)
    learning(['gse220605','baron','kang'],'learning');learning(['cellbench'],'cellbench-learning')
    state=json.loads((data/'state-curves.json').read_text())
    sm=['shared_count4','DSSC-paper-pcc','raw_free','shared_count_random4','emixed-rna','dwls-author-python','rna-sieve','blend-default-full-rna','blend-emmap-full-rna']
    fig,ax=plt.subplots(1,2,figsize=(5.5,2.65))
    for j,m in enumerate(sm):
        rr=[r for r in state if r['method']==m];x=[r['strength'] for r in rr]
        for a,key in zip(ax,['MSE','L1_drift']):
            y=[np.sqrt(r[key])*100 if key=='MSE' else r[key] for r in rr]
            a.plot(x,y,marker='o',ms=2.3,color=COLORS[j],ls='--' if j>4 else '-',label=LABELS[m])
    for a,title,ylabel in zip(ax,['a  Absolute composition error','b  Prediction drift'],['RMSE ×100','L₁ distance']):
        a.set(title=title,xlabel='State strength ρ',ylabel=ylabel);a.set_ylim(bottom=0);a.set_xticks([0,.25,.5,.75,1])
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,handlelength=1.4,columnspacing=.8)
    fig.tight_layout(rect=[0,.17,1,1],pad=.5,w_pad=1);save(fig,'state')
    # Reference response plus the selected three-database annotation family.
    source=rows(data,'source_response');src=[r for r in source if r['case_id']=='101|ctrl']
    columns=list(dict.fromkeys((r['type'],r['source_donor']) for r in src));mat=np.full((4,len(columns)),np.nan)
    for r in src:mat[int(r['program']),columns.index((r['type'],r['source_donor']))]=float(r['log2_relative_allocation'])
    enr=rows(data,'enrichment_all');case=[r for r in enr if r['case_id']=='101|ctrl' and float(r['q_ORA'])<=.05 and float(r['q_expression_matched'])<=.05]
    case.sort(key=lambda r:max(float(r['q_ORA']),float(r['q_expression_matched'])))
    chosen=[];seen=set()
    for program in range(4):
        candidates=[r for r in case if int(r['program'])==program]
        if candidates:
            r=candidates[0];chosen.append(r);seen.add(r['term'])
    for r in case:
        if r['term'] not in seen: chosen.append(r);seen.add(r['term'])
        if len(chosen)>=5:break
    fig=plt.figure(figsize=(5.5,4.1));gs=fig.add_gridspec(3,1,height_ratios=[1.0,1.35,.85],hspace=.85)
    a=fig.add_subplot(gs[0]);im=a.imshow(mat,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2)
    types=list(dict.fromkeys(t for t,d in columns));pos=[np.mean([i for i,(t,d) in enumerate(columns) if t==ty]) for ty in types]
    short={'CD14+ Monocytes':'CD14 mono','FCGR3A+ Monocytes':'FCGR3A mono'}
    a.set_xticks(pos,[short.get(t,t.replace(' cells','')) for t in types],fontsize=6.2);a.set_yticks(range(4),['P1','P2','P3','P4']);a.set_title('a  Within-type source patterns',loc='left')
    cb=fig.colorbar(im,ax=a,fraction=.035,pad=.02);cb.set_label('log₂ allocation / exposure',fontsize=6.3)
    a=fig.add_subplot(gs[1]);bar_ax=a;vals=[-np.log10(max(float(r['q_expression_matched']),1e-12)) for r in chosen]
    a.barh(range(len(chosen)),vals,color=COLORS[0]);a.set_yticks(range(len(chosen)),[textwrap.fill(r['term'].split(' (')[0],37)+' [P'+str(int(r['program'])+1)+']' for r in chosen],fontsize=6.1);a.invert_yaxis();a.set_xlabel('−log₁₀ matched q (ordinary q ≤ .05)');a.set_title('b  Jointly supported terms in the example',loc='left')
    a=fig.add_subplot(gs[2]);rec=rows(data,'term-recurrence');terms=['cytoplasmic translation','innate immune response'];x=np.arange(2)
    for off,cond,color in [(-.18,'ctrl',COLORS[0]),(.18,'stim',COLORS[1])]:
        v=[int(next(r['distinct_heldout_donors'] for r in rec if r['dataset']=='kang' and r['condition']==cond and r['term'].lower().split(' (')[0]==t)) for t in terms]
        a.bar(x+off,v,.34,color=color,label=cond)
    a.set_xticks(x,['Cytoplasmic translation','Innate immune response']);a.set_ylim(0,8.8);a.set_yticks([0,4,8]);a.set_ylabel('Donors / 8');a.set_title('c  Recurrence across donor exclusions',loc='left');a.legend(frameon=False,ncol=2,loc='upper right')
    fig.subplots_adjust(left=.1,right=.96,top=.94,bottom=.08)
    pos=bar_ax.get_position();bar_ax.set_position([.43,pos.y0,.53,pos.height]);save(fig,'function')
    cost=rows(data,'efficiency-matched-DSSC');fig,ax=plt.subplots(1,2,figsize=(5.5,2.5))
    ds=['gse220605','baron','kang'];x=np.arange(3)
    for j,m in enumerate(['GPGA','DSSC']):
        rr=[next(r for r in cost if r['dataset']==d and r['method']==m) for d in ds]
        for a,k in zip(ax,['cold','conditional_query']):
            a.bar(x+(j-.5)*.34,[float(r[k+'_mean_seconds']) for r in rr],.34,yerr=[float(r[k+'_sd_seconds']) for r in rr],color=COLORS[j],label=m,error_kw={'lw':.65,'capsize':2})
    for a,title in zip(ax,['a  Cold full pipeline','b  Conditional whole batch']):
        a.set_xticks(x,['GSE220605','Baron','Kang'],rotation=15);a.set_yscale('log');a.set_ylabel('Seconds (log scale)');a.set_title(title,loc='left');a.legend(frameon=False)
    fig.tight_layout(pad=.6,w_pad=1);save(fig,'efficiency')
    # Islet scatter vectors are re-used from their original completed fit.
    fit=clinical/'pancreas-core-fit-v1';done=json.loads((fit/'completed.json').read_text())
    assert done['complete']
    for name in ['metadata.json','panel-1000-predictions.npz']:
        item=done['artifacts'][name];assert hashlib.sha256((fit/name).read_bytes()).hexdigest()==item['sha256']
    meta=json.loads((fit/'metadata.json').read_text())
    with np.load(fit/'panel-1000-predictions.npz',allow_pickle=False) as z:
        assert z['sample_ids'].tolist()==[r['sample_id'] for r in meta]
        beta=z['GPGA'][:,z['type_names'].tolist().index('beta')];valid=z['GPGA__qualified']
    def num(v):
        try:return float(v)
        except (TypeError,ValueError):return np.nan
    hba=np.array([num(r['hba1c']) for r in meta]);keep=np.isfinite(hba);assert keep.sum()==77 and valid[keep].all()
    app=json.loads((data/'applications-GPGA.json').read_text());br=app['primary']['blood']
    fig,ax=plt.subplots(1,3,figsize=(5.5,2.5),gridspec_kw={'width_ratios':[1.0,1.15,.9]})
    a=ax[0];a.scatter(hba[keep],beta[keep],s=8,alpha=.65,color=COLORS[0],lw=0);a.set(xlabel='HbA1c (%)',ylabel='β-cell RNA contribution',title='a  Islet association',ylim=(0,1));a.text(.98,.98,'ρ = −0.464\nn = 77',ha='right',va='top',transform=a.transAxes,fontsize=7)
    for j,r in enumerate(br):
        for off,key,col,lab in [(-.17,'measured_flow_age','#8b919a','Measured flow'),(.17,'OOF_flow_age',COLORS[0],'GPGA readout')]:
            st=r[key];v=st['r'];lo,hi=st['interval'];ax[1].barh(j+off,v,.28,color=col,label=lab if j==0 else None);ax[1].errorbar(v,j+off,xerr=[[v-lo],[hi-v]],fmt='none',color='#333333',lw=.6,capsize=1.8)
        st=r['independent_flow_concordance'];v=st['r'];lo,hi=st['interval'];ax[2].barh(j,v,.5,color=COLORS[0]);ax[2].errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='none',color='#333333',lw=.6,capsize=1.8)
    for a in ax[1:]:a.set_yticks(range(3),['NK','Total T','CD8 T']);a.invert_yaxis();a.axvline(0,color='.6',ls=':',lw=.6)
    ax[1].set(title='b  Age associations',xlabel='Correlation',xlim=(-.65,.65));ax[2].set(title='c  Flow concordance',xlabel='Correlation',xlim=(0,.8))
    ax[1].legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.25),ncol=2,fontsize=6)
    fig.tight_layout(rect=[0,.07,1,1],pad=.4,w_pad=.6);save(fig,'applications')
    # Supplementary panels are split to keep every axis readable at text width.
    td=rows(data,'per-type-errors');sc=rows(data,'prediction-scatter');refs=rows(data,'reference-absolute-errors')
    component_names=component_labels()
    diagnostic=[]
    for d in ['gse220605','baron','kang','cellbench']:
        rr=[r for r in td if r['dataset']==d];methods=list(dict.fromkeys(r['method'] for r in rr));types=list(dict.fromkeys(r['type'] for r in rr))
        mat=np.array([[float(next(r['RMSE_x100'] for r in rr if r['method']==m and r['type']==t)) for t in types] for m in methods])
        fig,a=plt.subplots(figsize=(5.5,2.9));im=a.imshow(mat,aspect='auto',cmap='YlGnBu');a.set_yticks(range(len(methods)),[LABELS.get(m,m) for m in methods]);a.set_xticks(range(len(types)),[component_names.get((d,t),t.replace(' cells','').replace(' Monocytes',' mono').replace('_',' ')) for t in types],rotation=20,ha='right');a.set_title(NAMES[d]+' — absolute type errors',loc='left');cb=fig.colorbar(im,ax=a,pad=.02);cb.set_label('RMSE ×100')
        for i in range(len(methods)):
            for j in range(len(types)):a.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=5.7,color='white' if mat[i,j]>.55*mat.max() else '#222222')
        fig.tight_layout(pad=.5);save(fig,'type-'+d)
        for part in range(2):
            ms=methods[part*6:(part+1)*6];fig,axes=plt.subplots(2,3,figsize=(5.5,3.35))
            for a,m in zip(axes.flat,ms):
                points=[r for r in sc if r['dataset']==d and r['method']==m];a.scatter([float(r['truth']) for r in points],[float(r['prediction']) for r in points],s=4,alpha=.45,color=COLORS[0],lw=0);a.plot([0,1],[0,1],color='.45',lw=.6,ls=':');a.set(xlim=(0,1),ylim=(0,1),title=LABELS.get(m,m),xlabel='Truth',ylabel='Prediction');a.set_xticks([0,.5,1]);a.set_yticks([0,.5,1])
            for a in list(axes.flat)[len(ms):]:a.set_visible(False)
            fig.tight_layout(pad=.5,h_pad=.9,w_pad=.8);save(fig,f'scatter-{d}-{part+1}')
        diagnostic.append(d)
    rp=[]
    for d in ['kang','baron']:
        for scope in ['fixed_original_queries','whole_cohort_deletion']:
            rr=[r for r in refs if r['dataset']==d and r['scope']==scope]
            if not rr:continue
            methods=list(dict.fromkeys(r['method'] for r in rr));om=list(dict.fromkeys(r['omitted'] for r in rr));fig,a=plt.subplots(figsize=(5.5,2.25));x=np.arange(len(om));width=.8/len(methods)
            method_colors={m:COLORS[j] for j,m in enumerate(sm)}
            for j,m in enumerate(methods):a.bar(x+(j-(len(methods)-1)/2)*width,[100*float(next(r['RMSE'] for r in rr if r['method']==m and r['omitted']==o)) for o in om],width,color=method_colors.get(m,COLORS[j]),label=LABELS.get(m,m))
            a.set_xticks(x,om);a.set(xlabel='Omitted reference donor',ylabel='RMSE ×100',title=NAMES[d]+' — '+scope.replace('_',' '));a.set_ylim(bottom=0);a.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.28));fig.tight_layout(rect=[0,.09,1,1],pad=.4);name='reference-'+d+'-'+scope;save(fig,name);rp.append((d,scope,name))
    dc=json.loads((data/'state-donor-curves.json').read_text());fig,axes=plt.subplots(2,4,figsize=(5.5,2.8))
    for a,donor in zip(axes.flat,dict.fromkeys(r['donor'] for r in dc)):
        for m,col in [('shared_count4',COLORS[0]),('DSSC-paper-pcc',COLORS[1])]:
            rr=[r for r in dc if r['donor']==donor and r['method']==m];a.plot([r['strength'] for r in rr],[100*np.sqrt(r['MSE']) for r in rr],'-o',ms=2,color=col,label=LABELS[m])
        a.set_title('Donor '+donor,loc='left');a.set_xticks([0,.5,1]);a.set_ylim(bottom=0)
    fig.supxlabel('State strength ρ',fontsize=8,y=.07);fig.supylabel('RMSE ×100',fontsize=8);fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.015),ncol=2,frameon=False);fig.tight_layout(rect=[.02,.16,1,1],pad=.5);save(fig,'state-donors')
    return {'diagnostic_datasets':diagnostic,'reference_panels':rp,'clinical_parent_sha256':hashlib.sha256((fit/'completed.json').read_bytes()).hexdigest(),
        'islet_scatter':[{'HbA1c':float(x),'beta_RNA':float(y)} for x,y in zip(hba[keep],beta[keep])]}
