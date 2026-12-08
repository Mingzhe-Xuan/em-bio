"""Source-matched response coherence and shared-amplitude interaction evidence."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from emfm.evaluation.program_evidence.statistics import partition,permute_within_strata,bh_adjust,heldout_response
from emfm.evaluation.paired_analysis.study import write_json,write_rows


def response_statistics(control,stimulated,labels,source_weights,*,pseudocount):
    a,b=np.asarray(control,float),np.asarray(stimulated,float)
    h=heldout_response(a,b,labels,pseudocount=pseudocount)
    z=partition(labels,len(a));w=np.asarray(source_weights,float)
    if w.shape!=z.shape or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:
        raise ValueError('Fixed nonnegative source-only gene RNA weights required')
    normalized=[(x+pseudocount)/(x+pseudocount).sum(0) for x in (a,b)]
    gene_log=np.log2(normalized[1]/normalized[0]);M=len(h)
    numerator=np.zeros_like(h);denominator=np.bincount(z,weights=w,minlength=M)
    np.add.at(numerator,z,w[:,None]*np.sign(gene_log))
    coherence=np.divide(np.abs(numerator),denominator[:,None],out=np.zeros_like(h),where=denominator[:,None]>0)
    interaction=h-h.mean(1,keepdims=True)-h.mean(0,keepdims=True)+h.mean()
    return {'coherence':coherence,'coherence_eligible':denominator>0,'program_response':h,
            'interaction_RMS':float(np.sqrt(np.mean(interaction**2))),'gene_response':gene_log}


def matched_comparison(a,b,z,weights,strata,*,pseudocount,repeats,seed):
    if type(repeats) is not int or repeats<1:raise ValueError('Explicit positive matched-null repeat count required')
    observed=response_statistics(a,b,z,weights,pseudocount=pseudocount)
    rng=np.random.default_rng(seed);null_C=[];null_I=[];eligible=[];changed=[]
    for _ in range(repeats):
        randomized=permute_within_strata(z,strata,rng)
        r=response_statistics(a,b,randomized,weights,pseudocount=pseudocount)
        null_C.append(r['coherence']);null_I.append(r['interaction_RMS']);eligible.append(r['coherence_eligible'])
        changed.append(int(np.sum(randomized!=z)))
    null_C=np.asarray(null_C);null_I=np.asarray(null_I);eligible=np.asarray(eligible)
    # A null group without source RNA cannot supply evidence against that null.
    exceed=(null_C>=observed['coherence']) | ~eligible[:,:,None]
    p_C=(1+exceed.sum(0))/(repeats+1)
    p_C[~observed['coherence_eligible'],:]=1.
    p_I=float((1+np.sum(null_I<=observed['interaction_RMS']))/(repeats+1))
    return {**observed,'p_coherence':p_C,'p_interaction':p_I,'null_coherence':null_C,
            'null_interaction':null_I,'null_coherence_eligible':eligible,'changed_gene_counts':np.asarray(changed),
            'seed':seed,'repeats':repeats}


def assemble_case(gene_rows,mapping_rows,program_rows,case,settings):
    identity={k:case[k] for k in ('dataset','case_id','donor','condition')}
    if (identity['dataset']!='kang' or identity['condition']!=settings['condition']
            or not case.get('whole_query_donor_excluded') or not case.get('paired_response_available')):
        raise ValueError('Original control programs with whole paired donor excluded required')
    groups=settings['M'];types=settings['types'];mapping={}
    for r in mapping_rows:
        if any(r[k]!=identity[k] for k in identity):raise ValueError('Exact source mapping identity required')
        position=int(r['panel_position'])
        info=(int(r['gene_position']),int(r['program']),float(r['mean_source_relative_RNA']),int(r['matched_null_stratum']))
        if position in mapping and mapping[position]!=info:raise ValueError('Database copies must retain identical source-only axes/strata')
        mapping[position]=info
    if not mapping or set(mapping)!=set(range(len(mapping))):raise ValueError('Every original panel position required')
    ordered=[mapping[i] for i in range(len(mapping))];genes=[r[0] for r in ordered]
    if len(set(genes))!=len(genes):raise ValueError('Unique original genes required')
    z=partition(np.array([r[1] for r in ordered],int),len(genes))
    if len(np.unique(z))!=groups:raise ValueError('Frozen original program capacity required')
    weights=np.array([r[2] for r in ordered]);strata=np.array([r[3] for r in ordered]);lookup={g:i for i,g in enumerate(genes)}
    a=np.zeros((len(genes),len(types)));b=a.copy();recorded=a.copy();seen=set()
    for r in gene_rows:
        if any(r[k]!=identity[k] for k in identity):raise ValueError('Exact paired gene identity required')
        key=int(r['gene_position']),r['type']
        if key in seen or key[0] not in lookup or key[1] not in types:raise ValueError('Complete unique gene/type response axis required')
        seen.add(key);i,j=lookup[key[0]],types.index(key[1])
        if int(r['program'])!=z[i]:raise ValueError('Original heldout response program labels changed')
        a[i,j],b[i,j],recorded[i,j]=float(r['raw_control_count']),float(r['raw_stimulated_count']),float(r['log2_relative_panel_response'])
    if len(seen)!=len(genes)*len(types):raise ValueError('No omitted heldout gene/type rows allowed')
    replay=response_statistics(a,b,z,weights,pseudocount=settings['pseudocount'])
    if not np.allclose(recorded,replay['gene_response'],atol=1e-12,rtol=0):raise ValueError('Original gene response replay failed')
    expected={(m,t) for m in range(groups) for t in types};seen=set()
    for r in program_rows:
        if any(r[k]!=identity[k] for k in identity):raise ValueError('Exact original program response identity required')
        key=int(r['program']),r['type']
        if key not in expected or key in seen:raise ValueError('Unique original program/type rows required')
        seen.add(key)
        if abs(float(r['log2_relative_panel_response'])-replay['program_response'][key[0],types.index(key[1])])>1e-12:
            raise ValueError('Original grouped response replay failed')
    if seen!=expected:raise ValueError('Every original program/type response required')
    return a,b,z,weights,strata


def read_rows(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream,delimiter='\t'))


def run(parent,settings,output):
    parent,output=Path(parent),Path(output)
    case_rows=json.loads((parent/'case_evidence.json').read_text())
    cases=[r for r in case_rows if r['dataset']=='kang' and r['condition']==settings['condition']]
    if (len(cases)!=len(settings['donors']) or {r['donor'] for r in cases}!=set(settings['donors'])
            or len({r['case_id'] for r in cases})!=len(cases)):
        raise ValueError('All eight original paired control donor cases required')
    tables={name:read_rows(parent/(name+'.tsv')) for name in ['heldout_gene_response','program_gene_mapping','heldout_response']}
    rows=[];nulls={};audit=[]
    for donor in settings['donors']:
        case=next(r for r in cases if r['donor']==donor)
        selected={name:[r for r in table if r['dataset']=='kang' and r['case_id']==case['case_id']] for name,table in tables.items()}
        a,b,z,w,strata=assemble_case(selected['heldout_gene_response'],selected['program_gene_mapping'],selected['heldout_response'],case,settings)
        seed=int.from_bytes(hashlib.sha256((str(settings['seed'])+'|'+case['case_id']+'|response-matched').encode()).digest()[:8],'big')
        r=matched_comparison(a,b,z,w,strata,pseudocount=settings['pseudocount'],repeats=settings['repeats'],seed=seed)
        for m in range(settings['M']):
            for k,t in enumerate(settings['types']):
                valid=bool(r['coherence_eligible'][m])
                rows.append({'donor':donor,'case_id':case['case_id'],'kind':'gene_sign_coherence','program':m,'type':t,
                    'source_RNA_weighted_coherence':float(r['coherence'][m,k]) if valid else None,
                    'eligible':valid,'source_supported_genes':int(np.sum((z==m)&(w>0))),
                    'program_genes':int(np.sum(z==m)),'single_supported_gene_trivial':int(np.sum((z==m)&(w>0)))==1,
                    'null_groups_without_source_RNA':int(np.sum(~r['null_coherence_eligible'][:,m])),
                    'p_matched':float(r['p_coherence'][m,k]),'tail':'higher_coherence',
                    'program_response':float(r['program_response'][m,k])})
        rows.append({'donor':donor,'case_id':case['case_id'],'kind':'shared_amplitude_interaction',
            'interaction_RMS_log2':r['interaction_RMS'],'p_matched':r['p_interaction'],'tail':'lower_interaction',
            'program':None,'type':None,'eligible':True,'necessary_not_sufficient_for_shared_amplitude':True})
        prefix='donor_'+donor
        for key in ['null_coherence','null_interaction','null_coherence_eligible','changed_gene_counts']:
            nulls[prefix+'_'+key]=r[key]
        audit.append({'donor':donor,'case_id':case['case_id'],'seed':seed,'genes':len(z),'program_sizes':np.bincount(z).tolist(),
            'stratum_sizes':{str(int(s)):int(np.sum(strata==s)) for s in np.unique(strata)},
            'original_gene_and_program_response_replayed':True,'whole_query_donor_excluded':True,
            'same_permutation_across_types':True,'source_only_weights_and_strata':True,
            'gene_correlation_removed_by_matching':False,'new_independent_donors':0})
    counts={kind:sum(r['kind']==kind for r in rows) for kind in ['gene_sign_coherence','shared_amplitude_interaction']}
    if counts!={'gene_sign_coherence':settings['expected_coherence_tests'],'shared_amplitude_interaction':settings['expected_interaction_tests']}:
        raise ValueError('Complete predeclared response comparison family required')
    for row,q in zip(rows,bh_adjust([r['p_matched'] for r in rows])):row['q_matched_BH']=float(q)
    write_json(output/'comparisons.json',rows);write_json(output/'case_audit.json',audit)
    np.savez_compressed(output/'null_statistics.npz',**nulls)
    write_rows(output/'coherence.tsv',[r for r in rows if r['kind']=='gene_sign_coherence'])
    write_rows(output/'interaction.tsv',[r for r in rows if r['kind']=='shared_amplitude_interaction'])
    summary={'donors':len(cases),'tests':len(rows),'test_counts':counts,'joint_BH_family':'All donor/program/type coherence plus donor interaction comparisons',
        'repeats':settings['repeats'],'comparisons_q_le_0_05':{kind:sum(r['q_matched_BH']<=.05 for r in rows if r['kind']==kind) for kind in counts},
        'independent_biological_donors':len(cases),'gene_type_program_rows_are_not_independent_donors':True,
        'matched_random_partition_comparisons_not_condition_randomization':True,
        'pathway_activation_or_global_FDR_guarantee_claimed':False,'source_or_query_fits_changed':False}
    write_json(output/'summary.json',summary)
    return summary


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);rows=json.loads((output/'comparisons.json').read_text());cases=json.loads((output/'case_audit.json').read_text())
    n=len(cases);fig,axes=plt.subplots((n+1)//2,2,figsize=(12,3.6*((n+1)//2)),squeeze=False,layout='constrained')
    for ax,case in zip(axes.flat,cases):
        selected=[r for r in rows if r['donor']==case['donor'] and r['kind']=='gene_sign_coherence']
        types=list(dict.fromkeys(r['type'] for r in selected));M=len(case['program_sizes']);values=np.full((M,len(types)),np.nan)
        for r in selected:
            if r['eligible']:values[r['program'],types.index(r['type'])]=r['source_RNA_weighted_coherence']
        artist=ax.imshow(values,vmin=0,vmax=1,cmap='viridis',aspect='auto')
        ax.set_xticks(range(len(types)),types,rotation=40,ha='right',fontsize=7);ax.set_yticks(range(M),['Program '+str(m) for m in range(M)])
        ax.set_title('Held-out donor '+case['donor']+' (program IDs local to this fold)',fontsize=9)
        for r in selected:
            ax.text(types.index(r['type']),r['program'],'q='+format(r['q_matched_BH'],'.2f'),ha='center',va='center',fontsize=6,color='white' if values[r['program'],types.index(r['type'])]<.5 else 'black')
    for ax in list(axes.flat)[n:]:ax.set_axis_off()
    fig.colorbar(artist,ax=list(axes.flat)[:n],shrink=.6,label='Source-RNA-weighted gene sign coherence')
    fig.suptitle('Independent paired IFN response; source-matched random partitions; one joint BH family')
    for ext in ['pdf','svg']:fig.savefig(output/('response_coherence.'+ext))
    plt.close(fig)
    with np.load(output/'null_statistics.npz',allow_pickle=False) as arrays:
        distributions=[arrays['donor_'+c['donor']+'_null_interaction'] for c in cases]
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');ax.boxplot(distributions,tick_labels=[c['donor'] for c in cases],showfliers=False)
    chosen=[next(r for r in rows if r['donor']==c['donor'] and r['kind']=='shared_amplitude_interaction') for c in cases]
    ax.scatter(range(1,n+1),[r['interaction_RMS_log2'] for r in chosen],color='tab:red',zorder=3,label='Observed frozen programs')
    for i,r in enumerate(chosen,1):ax.annotate('q='+format(r['q_matched_BH'],'.2f'),(i,r['interaction_RMS_log2']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xlabel('Held-out donor (eight biological units)');ax.set_ylabel('Program x type interaction RMS (log2)')
    ax.set_title('Common amplitude requires small interaction; boxes are source-matched random partitions',fontsize=10);ax.legend();ax.grid(axis='y',alpha=.2)
    for ext in ['pdf','svg']:fig.savefig(output/('response_interaction.'+ext))
    plt.close(fig)
