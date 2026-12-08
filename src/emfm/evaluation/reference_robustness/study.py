"""Relearn programs and native EMixed, retaining every original failed query."""
import gzip,json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.program_screen.evaluate import serializable
from emfm.evaluation.paired_analysis.study import write_json
from emfm.evaluation.donor_bootstrap.design import canonical_partition
from emfm.evaluation.donor_bootstrap.fitting import ERRORS,prediction_record
from emfm.evaluation.donor_bootstrap.study import replay
from emfm.evaluation.capacity_evidence.study import adjusted_rand
from .perturb import perturbed_case,DEPTHS,FRACTIONS


def aggregate(rows,cases,seeds,scenario,level,methods):
    selected=[r for r in rows if r['scenario']==scenario and r['level']==level]
    expected={(c['inference'].case_id,s,m) for c in cases for s in seeds for m in methods}
    keys=[(r['case_id'],r['seed'],r['method']) for r in selected]
    if len(keys)!=len(set(keys)) or set(keys)!=expected:raise ValueError('Complete original query x seed x method denominator required')
    donors=sorted({r['donor'] for r in selected});out=[]
    for method in methods:
        data=[r for r in selected if r['method']==method];valid=all(r['qualified'] for r in data)
        mse=[np.mean([r['MSE'] for r in data if r['donor']==d]) for d in donors] if valid else None
        out.append({'scenario':scenario,'level':level,'method':method,'expected_query_seed_rows':len(cases)*len(seeds),
            'qualified_query_seed_rows':sum(r['qualified'] for r in data),'complete':valid,
            'RMSE':float(np.sqrt(np.mean(mse))) if valid else None,'independent_original_donors':len(donors),
            'seeds_are_technical_not_biological_replicates':True,'successful_subset_score_produced':False})
    return out


def run(cases,genes,bootstrap_settings,model_plan,dataset,output,fit,seeds,scenario):
    output=Path(output);rule=bootstrap_settings['datasets'][dataset];began=perf_counter()
    methods=['shared_count4','raw_free','emixed-rna'];rows=[];audits=[];unique=0;reuse=0;cache={}
    levels=DEPTHS if scenario=='reference_depth' else FRACTIONS
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace:
        def original_fit(context,multiplicity):return fit(context,rule['donors'],multiplicity)
        original,replay_audit=replay(cases,rule,bootstrap_settings,original_fit,trace)
        for method,expected in bootstrap_settings['replay_RMSE'][dataset].items():
            value=replay_audit['RMSE'][method]
            if value is None or abs(value-expected)>bootstrap_settings['replay_tolerance']:replay_audit['complete']=False
        write_json(output/'all-ones-replay.json',replay_audit)
        if not replay_audit['complete']:raise ValueError('Exact original estimator replay required before any robustness score')
        for level in levels:
            for seed in seeds:
                for case in cases:
                    context=case['inference'];new,cohort,audit=perturbed_case(context,genes[context.case_id],rule['donors'],scenario,level,seed)
                    signature=(context.case_id,tuple(new.source_donors),tuple(x.tobytes() for x in new.source_by_type))
                    cached=signature in cache
                    if cached:record=cache[signature];reuse+=1
                    elif level==1:record=original[context.case_id];cache[signature]=record;reuse+=1
                    else:
                        unique+=1
                        try:record=fit(new,cohort,{d:1 for d in cohort})
                        except ERRORS as exc:
                            failed={'qualified':False,'prediction':None,'status':'reference_support_or_fit_exception','error':type(exc).__name__+': '+str(exc)}
                            record={'methods':{m:dict(failed) for m in bootstrap_settings['methods']},'raw_initialization':{'converged':False},'count_labels':None}
                        cache[signature]=record
                        trace.write(json.dumps({'scenario':scenario,'level':level,'seed':seed,'case_id':context.case_id,'fit':record},default=serializable,allow_nan=False)+'\n');trace.flush()
                    records={**record['methods'],'raw_free':prediction_record(record['raw_initialization'],len(context.types))}
                    labels=record.get('count_labels');same=labels is not None and canonical_partition(labels)==canonical_partition(case['original_labels'])
                    audits.append({'case_id':context.case_id,**audit,'fit_reused':cached or level==1,'hard_partition_equal_to_original_up_to_label_names':same,
                        'ARI_to_original_partition':adjusted_rand(labels,case['original_labels']) if labels is not None else None,
                        'source_program_qualified':record.get('source_program_qualified',False)})
                    for method,value in records.items():
                        q=value['prediction'];valid=value['qualified'];truth=np.asarray(case['truth'])
                        mse=float(np.mean((np.asarray(q)-truth)**2)) if valid else None
                        rows.append({'scenario':scenario,'level':level,'seed':seed,'case_id':context.case_id,'donor':context.query_donor,
                            'condition':context.condition,'method':method,**value,'MSE':mse,'truth':truth.tolist()})
                write_json(output/'progress.json',{'scenario':scenario,'level':level,'seed':seed,'method_rows':len(rows),'new_query_refits':unique,'reused_query_fits':reuse})
    points=[r for level in levels for r in aggregate(rows,cases,seeds,scenario,level,methods)]
    write_json(output/'query-method-results.json',rows);write_json(output/'source-audits.json',audits);write_json(output/'curve-points.json',points)
    summary={'dataset':dataset,'scenario':scenario,'levels':levels,'seeds':seeds,'method_rows':len(rows),'points':points,
        'new_original_query_refits':len(original),'new_perturbed_query_refits':unique,'reused_query_fits':reuse,
        'reference_and_programs_refitted':True,'query_and_scoring_truth_unchanged':True,'fixed_original_panels':True,
        'no_cell_scarcity_or_gene_missingness_claim':True,'seconds':perf_counter()-began}
    write_json(output/'summary.json',summary);return summary


def checked_plot_points(points,dataset,scenario):
    if dataset not in ['kang','baron'] or scenario not in ['reference_depth','reference_units']:
        raise ValueError('Original named dataset and reference intervention required')
    levels=DEPTHS if scenario=='reference_depth' else FRACTIONS
    keys=[(r['scenario'],r['level'],r['method']) for r in points]
    expected={(scenario,x,m) for x in levels for m in ['shared_count4','raw_free','emixed-rna']}
    if len(keys)!=len(set(keys)) or set(keys)!=expected:raise ValueError('Complete unique original method/retention grid required')
    n=8 if dataset=='kang' else 4;queries=80 if dataset=='kang' else 20
    for r in points:
        if (r['independent_original_donors']!=n or r['expected_query_seed_rows']!=queries
                or not 0<=r['qualified_query_seed_rows']<=queries or r['successful_subset_score_produced']
                or not r['seeds_are_technical_not_biological_replicates']
                or r['complete']!=(r['qualified_query_seed_rows']==queries)):
            raise ValueError('Original donor identities and full failure denominator required')
        if r['complete']:
            if r['RMSE'] is None or not np.isfinite(r['RMSE']) or r['RMSE']<0:raise ValueError('Complete finite original RMSE required')
        elif r['RMSE'] is not None:raise ValueError('No successful-subset point for incomplete original fits')
    return points


def plots(points,output,*,dataset=None,scenario=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),constrained_layout=True)
    if dataset is not None or scenario is not None:
        checked_plot_points(points,dataset,scenario)
        fig.suptitle(dataset.title()+': '+{'reference_depth':'reference RNA depth','reference_units':'distinct reference donors'}[scenario])
    for method in sorted({r['method'] for r in points}):
        data=sorted([r for r in points if r['method']==method],key=lambda r:r['level'])
        axes[0].plot([r['level'] for r in data],[r['RMSE'] if r['complete'] else np.nan for r in data],marker='o',label=method)
        axes[1].plot([r['level'] for r in data],[r['qualified_query_seed_rows']/r['expected_query_seed_rows'] for r in data],marker='o',label=method)
    axes[0].set_ylabel('Original-panel RNA RMSE');axes[1].set_ylabel('Qualified query-seed fraction')
    for ax in axes:
        ax.set_xlabel('Reference RNA retained' if scenario=='reference_depth' else 'Nominal donor retention (rounded up)' if scenario=='reference_units' else 'Reference retention fraction')
        ax.grid(alpha=.2)
    axes[1].set_ylim(-.02,1.02);axes[0].legend(fontsize=7)
    for extension in ['pdf','svg']:fig.savefig(Path(output)/('reference-robustness.'+extension),bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
