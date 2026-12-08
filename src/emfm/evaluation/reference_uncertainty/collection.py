"""Read-only complete-design validation and scientific figures."""
import json
from pathlib import Path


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


def plot_deletions(datasets,output):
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
        ax.scatter(x,values,color='#1d647e',s=30,label='Whole-cohort deletion refit',zorder=3)
        for i,r in enumerate(rows):
            if not r['complete']:ax.text(i,0,'failed',rotation=90,fontsize=8,va='bottom')
        ax.set_xticks(x,labels=[r['omitted'] for r in rows],rotation=45,ha='right')
        ax.set_xlabel('Omitted original donor')
        ax.set_ylabel('RMSE(M4) - RMSE(EMixed)')
        ax.set_title(name.capitalize()+': complete donor deletion grid')
        ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7,loc='best')
    figure.suptitle('Full reference/program/signature refits; finite-cohort sensitivity, not a population CI',fontsize=9)
    figure.tight_layout(rect=(0,0,1,.96))
    files=[]
    for extension in ['pdf','svg']:
        name='whole-cohort-deletion-effects.'+extension;figure.savefig(output/name);files.append(name)
    plt.close(figure);return files
