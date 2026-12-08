"""Describe complete capacity attempts without changing a fitted parameter."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from emfm.evaluation.program_screen.evaluate import write_json
from emfm.evaluation.count_supported_programs.diagnostics import fit_diagnostic


def adjusted_rand(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2:
        raise ValueError('Two aligned nontrivial gene axes required for ARI')
    _,i=np.unique(a,return_inverse=True);_,j=np.unique(b,return_inverse=True)
    table=np.zeros((i.max()+1,j.max()+1),dtype=np.int64);np.add.at(table,(i,j),1)
    choose=lambda x:float(np.sum(x*(x-1)/2))
    same=choose(table);left=choose(table.sum(1));right=choose(table.sum(0));pairs=len(a)*(len(a)-1)/2
    expected=left*right/pairs;maximum=(left+right)/2
    return 1. if maximum==expected else (same-expected)/(maximum-expected)


def complete_mean(values):
    values=list(values)
    return float(np.mean(values)) if values and all(v is not None and np.isfinite(v) for v in values) else None


def fit_reason(fit):
    if fit.get('converged'):return 'qualified'
    if fit.get('status') in ('source_partition_ineligible','source_partition_failed'):return 'source_partition_ineligible'
    if fit.get('error'):return 'fit_exception'
    trials=fit.get('trials',[])
    if not trials:return 'missing_trial_evidence'
    if not any(t.get('stationarity_passed') for t in trials):return 'failed_stationarity'
    if fit.get('locally_type_identified') is False:return 'failed_local_RNA_type_identification'
    return 'other_failed_gate'


def read_lines(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def analyze_point(directory,controller,dataset,groups):
    """The caller must validate the complete immutable producer before this read."""
    directory=Path(directory);summary=json.loads((directory/'summary.json').read_text())
    audits=json.loads((directory/'program-audits.json').read_text())
    native=dataset not in ('kang','baron')
    chosen=audits if native else [r for r in audits if r['dataset']==dataset]
    if not chosen:raise ValueError('Original source geometry evidence required')
    full=[]
    for r in chosen:
        f=r['programs']['count'];sizes=f.get('program_sizes')
        full.append({'dataset':dataset,'M':groups,'geometry':r.get('geometry',r.get('case_id')),
                     **fit_diagnostic(f),'program_sizes':sizes,
                     'smallest_program':min(sizes) if sizes is not None else None,
                     'largest_program':max(sizes) if sizes is not None else None})
    validations=[r for r in read_lines(directory/'source-validation.jsonl.gz') if native or r['dataset']==dataset]
    stability=[];validation_scores=[]
    for index,r in enumerate(validations):
        v=r['validation'];directions=v.get('directions',[])
        by={d['direction']:d for d in directions}
        a=by.get('A->B',{}).get('training_count_fit',{});b=by.get('B->A',{}).get('training_count_fit',{})
        qualified=bool(a.get('converged') and b.get('converged'))
        ari=adjusted_rand(a['labels'],b['labels']) if qualified else None
        stability.append({'dataset':dataset,'M':groups,'geometry':r.get('geometry',r.get('case_id',index)),
                          'qualified':qualified,'ARI':ari,'M1_trivial_partition':groups==1,
                          'directions_present':len(directions),'independent_donor_count_added':0})
        for direction in directions:
            scores=direction.get('scores',{})
            def difference(key):
                c,o=scores.get('count',{}),scores.get(key,{})
                return (c['hard_partition_NLL_per_RNA']-o['hard_partition_NLL_per_RNA']
                        if c.get('eligible') and o.get('eligible') else None)
            validation_scores.append({'dataset':dataset,'M':groups,'geometry':stability[-1]['geometry'],
                'direction':direction['direction'],'count_minus_random_NLL':difference('count_random'),
                'count_minus_one_NLL':difference('one_group')})
    traces=[]
    names={f'shared_count_M{groups}':'learned',f'shared_count_random_M{groups}':'random'}
    for r in read_lines(directory/'fit-traces.jsonl.gz'):
        if r['method'] not in names or (not native and r['dataset']!=dataset):continue
        f=r['fit'];traces.append({'dataset':dataset,'M':groups,'method':names[r['method']],
            'query':r.get('sample_id',r.get('case_id')),'geometry':r.get('geometry'),
            'reason':fit_reason(f),'converged':bool(f.get('converged')),
            **{k:f.get(k) for k in ('conditional_rank','component_parameters',
                'post_RNA_type_nullspace_coupling_norm','locally_type_identified','stationarity_gap')},
            'fit_seconds':r['attempt_wall_seconds'],
            'optimizer_iterations':sum(t.get('iterations',0) for t in f.get('trials',[]))})
    curves=[]
    for name,kind in names.items():
        records=[r for r in summary['metrics'] if r['method']==name and (native or r['dataset']==dataset)]
        if len(records)!=1:raise ValueError('Exactly one complete original metric per method required')
        r=records[0];total=r['folds' if native else 'cases'];good=r['certified_folds' if native else 'certified_cases']
        error=r['RMSE_all_folds' if native else 'RMSE_all_cases']
        if total!={'kang':16,'baron':4,'cellbench':8,'gse220605':6}[dataset] or not 0<=good<=total:
            raise ValueError('Original full evaluation denominator required')
        if (good==total)!=(error is not None):raise ValueError('No successful-only capacity score allowed')
        if kind=='learned':
            check=[c for c in controller['metrics'] if c['dataset']==dataset]
            if len(check)!=1 or check[0]['RMSE']!=error or check[0]['qualified_units']!=good:
                raise ValueError('Published controller metric replay failed')
        relevant=[t for t in traces if t['method']==kind]
        curves.append({'dataset':dataset,'M':groups,'method':kind,'RMSE':error,'units':total,'qualified_units':good,
            'unique_fit_attempts':len(relevant),'qualified_fit_attempts':sum(t['converged'] for t in relevant),
            'fit_reason_counts':dict(Counter(t['reason'] for t in relevant)),
            'bulk_fit_seconds':sum(t['fit_seconds'] for t in relevant),
            'bulk_optimizer_iterations':sum(t['optimizer_iterations'] for t in relevant),
            'source_geometries':len(full),'qualified_source_geometries':sum(r['qualified'] for r in full),
            'source_EM_reason_counts':dict(Counter(r['reason'] for r in full)),
            'source_half_pairs':len(stability),'qualified_half_pairs':sum(r['qualified'] for r in stability),
            'mean_ARI_all_half_pairs':complete_mean(r['ARI'] for r in stability),
            'M1_ARI_trivial':groups==1,
            'source_validation_directions':len(validation_scores),
            'source_geometries_without_directions':sum(not r['validation'].get('directions') for r in validations),
            'expected_source_validation_directions':2*len(validations),
            'count_minus_random_NLL_all_directions':complete_mean(r['count_minus_random_NLL'] for r in validation_scores)
                if len(validation_scores)==2*len(validations) else None,
            'count_minus_one_NLL_all_directions':complete_mean(r['count_minus_one_NLL'] for r in validation_scores)
                if len(validation_scores)==2*len(validations) else None,
            'mean_gene_posterior_entropy_all_geometries':complete_mean(r['mean_gene_posterior_entropy'] for r in full),
            'smallest_program_all_geometries':min(r['smallest_program'] for r in full)
                if all(r['smallest_program'] is not None for r in full) else None,
            'source_preparation_seconds_dataset':sum(r['preparation_seconds'] for r in chosen)
                if not native else summary['preparation_seconds'],
            'source_validation_seconds_dataset':sum(r['independent_validation_seconds'] for r in chosen)
                if not native else summary['independent_validation_seconds'],
            'native_preparation_includes_validation':native,
            'reference_fits_reused_across_queries':native,'independent_biological_units_added':0})
    return {'curves':curves,'source_geometries':full,'stability':stability,
            'validation_directions':validation_scores,'fit_diagnostics':traces}


def run(entries,output):
    output=Path(output);combined={k:[] for k in ('curves','source_geometries','stability','validation_directions','fit_diagnostics')}
    for entry in entries:
        point=analyze_point(entry['directory'],entry['controller_summary'],entry['dataset'],entry['M'])
        for key,rows in point.items():combined[key].extend(rows)
    expected={(d,m,k) for d in ('kang','baron','cellbench','gse220605') for m in (1,2,4,8,16) for k in ('learned','random')}
    keys=[(r['dataset'],r['M'],r['method']) for r in combined['curves']]
    if len(keys)!=40 or set(keys)!=expected:raise ValueError('Complete fixed grid without duplicates required')
    for key,rows in combined.items():write_json(output/(key+'.json'),rows)
    summary={'capacity_points':20,'method_points':40,'original_fits_changed':False,
             'main_M_reselected':False,'nominal_CI':False,'new_biological_replication':False,
             'new_fits':0,'M1_stability_is_trivial':True,'source_half_gene_selection_fully_nested':False,
             'half_pair_count_includes_unavailable_geometries':True,
             'fit_failure_does_not_prove_biological_misspecification':True}
    write_json(output/'summary.json',summary)
    return summary


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);rows=json.loads((output/'curves.json').read_text());names=[]
    for dataset in ('kang','baron','cellbench','gse220605'):
        fig,axes=plt.subplots(2,3,figsize=(12,6.5))
        for kind in ('learned','random'):
            selected=sorted((r for r in rows if r['dataset']==dataset and r['method']==kind),key=lambda r:r['M'])
            x=[r['M'] for r in selected]
            for ax,key in [(axes[0,0],'RMSE'),(axes[1,2],'bulk_fit_seconds')]:
                ax.plot(x,[np.nan if r[key] is None else r[key] for r in selected],marker='o',label=kind)
            axes[0,1].plot(x,[r['qualified_units']/r['units'] for r in selected],marker='o',label=kind)
        selected=sorted((r for r in rows if r['dataset']==dataset and r['method']=='learned'),key=lambda r:r['M'])
        for ax,key in [(axes[0,2],'mean_ARI_all_half_pairs'),(axes[1,0],'count_minus_random_NLL_all_directions'),
                       (axes[1,1],'mean_gene_posterior_entropy_all_geometries')]:
            ax.plot([r['M'] for r in selected],[np.nan if r[key] is None else r[key] for r in selected],marker='o')
        labels=['Original macro RMSE','Qualified original units / all units','A/B source-half ARI (M1 trivial)',
                'Held-out NLL(count) - NLL(random)','Mean gene membership entropy (nats)','Unique bulk fit seconds']
        for ax,label in zip(axes.flat,labels):
            ax.set_title(label,fontsize=9);ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16],[1,2,4,8,16])
            ax.set_xlabel('Program count M');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);axes[0,1].set_ylim(-.03,1.03);axes[1,0].axhline(0,color='0.5',linewidth=.8)
        fig.suptitle(dataset+': fixed fitted parents; missing scores remain gaps',fontsize=11)
        fig.tight_layout(rect=(0,0,1,.95))
        for ext in ('pdf','svg'):
            name='capacity_evidence_'+dataset+'.'+ext;fig.savefig(output/name);names.append(name)
        plt.close(fig)
    return names
