"""Read-only complete-design validation and scientific figures."""
import csv,json
from pathlib import Path
import numpy as np


def fixed_query_reference_omissions(anchor,deletions,donors,methods):
    """Keep all original queries; the omitted donor's own input is unchanged."""
    if len(set(donors))!=len(donors) or len(donors)<2 or len(methods)!=2 or len(set(methods))!=2:
        raise ValueError('Unique original query donor identities and two exact paired methods required')
    anchors={};refits={}
    for row in anchor:
        key=row['donor'],row['condition'],row['method']
        if key in anchors:raise ValueError('Unique original query/condition/method anchor required')
        anchors[key]=row
    conditions=sorted({r['condition'] for r in anchor})
    if not conditions:raise ValueError('Observed original query conditions required')
    expected={(d,c,m) for d in donors for c in conditions for m in methods}
    if set(anchors)!=expected:raise ValueError('All original query donors/conditions/methods required')
    for row in deletions:
        key=row['omitted'],row['donor'],row['condition'],row['method']
        if key in refits:raise ValueError('Unique whole-reference-omission refit per original query required')
        refits[key]=row
    required={(o,d,c,m) for o in donors for d,c,m in expected if d!=o}
    if set(refits)!=required:raise ValueError('Complete unchanged original query refit grid required')
    def mse(row):
        qualified=row['qualified']
        if type(qualified) is not bool and qualified not in ['True','False']:raise ValueError('Explicit original qualification flag required')
        if qualified is False or qualified=='False':return None
        value=float(row['MSE'])
        if not np.isfinite(value) or not 0<=value<=1:raise ValueError('Qualified finite original simplex MSE required')
        return value
    result=[]
    for omitted in donors:
        errors={m:[] for m in methods}
        for donor,condition,method in sorted(expected):
            key=donor,condition,method;original=anchors[key]
            row=original if donor==omitted else refits[(omitted,*key)]
            if row['case_id']!=original['case_id'] or row['truth']!=original['truth']:
                raise ValueError('Exactly the same query identity and RNA scoring truth required')
            errors[method].append(mse(row))
        scores={m:float(np.mean(v)) if all(x is not None for x in v) else None for m,v in errors.items()}
        complete=all(v is not None for v in scores.values());a,b=methods
        result.append({'omitted_reference_donor':omitted,'original_query_donors':len(donors),
            'query_conditions':len(donors)*len(conditions),'method_MSE':scores,
            'complete':complete,'delta_MSE':scores[a]-scores[b] if complete else None,
            'delta_RMSE':float(np.sqrt(scores[a])-np.sqrt(scores[b])) if complete else None,
            'omitted_donor_own_query_reuses_exact_anchor':True,'all_query_truth_and_weights_fixed':True})
    return result


def read_score_rows(path):
    with Path(path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))


def check_design(summary,rows,donors):
    if (len(set(donors))!=len(donors) or len(rows)!=len(donors)
            or len({r['omitted'] for r in rows})!=len(rows) or {r['omitted'] for r in rows}!=set(donors)
            or summary['original_donors']!=len(donors) or summary['recorded_deletions']!=len(donors)
            or summary['planned_deletions']!=len(donors)):
        raise ValueError('Every exact original donor deletion, with no duplicate or subset, required')
    if (summary['nominal_population_confidence_interval'] or summary['independent_deletion_replicates_claimed']
            or summary['successful_subset_range_produced']
            or not summary['whole_original_identity_deleted_from_queries_and_references']
            or not summary['all_remaining_queries_refitted'] or not summary['all_donor_conditions_paired']):
        raise ValueError('Whole-identity paired refit and finite-cohort interpretation required')
    for row in rows:
        if (set(row['remaining_donors'])!=set(donors)-{row['omitted']}
                or len(row['remaining_donors'])!=len(donors)-1
                or not row['reference_program_and_signature_refitted'] or row['successful_only_score_produced']):
            raise ValueError('Exact remaining real identities and complete refitting required')
        if not row['complete'] and (row['delta_MSE'] is not None or row['delta_RMSE'] is not None):
            raise ValueError('Failed deletion must retain null paired effects')
    full=all(r['complete'] for r in rows)
    if summary['complete_deletions']!=sum(r['complete'] for r in rows):raise ValueError('All failed deletions retained in denominator required')
    for key in ['complete_deletion_delta_MSE_range','complete_deletion_delta_RMSE_range']:
        if not full and summary[key] is not None:raise ValueError('No successful-only complete range allowed')
    return full


def plot_deletions(datasets,output,*,filename='whole-cohort-deletion-effects',fixed_queries=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    output=Path(output);figure,axes=plt.subplots(1,2,figsize=(9.4,3.9),squeeze=False)
    for ax,(name,summary,rows) in zip(axes[0],datasets):
        x=np.arange(len(rows));values=[r['delta_RMSE'] if r['complete'] else np.nan for r in rows]
        ax.axhline(0,color='.45',linewidth=.9)
        original=summary['original_RMSE']['shared_count4']-summary['original_RMSE']['emixed-rna']
        ax.axhline(original,color='#b65b20',linestyle='--',label='Original full cohort')
        ax.scatter(x,values,color='#1d647e',s=30,label='Fixed-query reference omission' if fixed_queries else 'Whole-cohort deletion refit',zorder=3)
        for i,r in enumerate(rows):
            if not r['complete']:ax.text(i,0,'failed',rotation=90,fontsize=8,va='bottom')
        ax.set_xticks(x,labels=[r['omitted_reference_donor'] if fixed_queries else r['omitted'] for r in rows],rotation=45,ha='right')
        ax.set_xlabel('Omitted original donor')
        ax.set_ylabel('RMSE(M4) - RMSE(EMixed)')
        ax.set_title(name.capitalize()+(': all original queries fixed' if fixed_queries else ': complete donor deletion grid'))
        ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7,loc='best')
    figure.suptitle('Full reference/program/signature refits; finite-cohort sensitivity, not a population CI',fontsize=9)
    figure.tight_layout(rect=(0,0,1,.96))
    files=[]
    for extension in ['pdf','svg']:
        name=filename+'.'+extension;figure.savefig(output/name);files.append(name)
    plt.close(figure);return files
