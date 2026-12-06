"""Rebuild original reference axes/pools; references use training cells only."""
import numpy as np
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.data.baron_pancreas.benchmark import training_reference


def prepare_cases(kang_counts,kang_meta,baseline,cohort,kang_parent,baron_counts,baron_meta,baron_plan,baron_parent):
    fields=baseline['metadata_fields'];missing=kang_meta[fields['type']].isna().to_numpy()
    if missing.sum()!=baseline['missing_type_policy']['expected_excluded_cells']:raise ValueError('Exact original labeled view required')
    kang_counts=kang_counts[~missing];kang_meta=kang_meta.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[kang_meta[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
    if sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(cohort['condition_order']):raise ValueError('Original discovery donor/condition axes required')
    result=[]
    for donor in cohort['donors']:
        training,audit=paired_training_counts(kang_counts,donors,conditions,labels,held_out=donor,condition_order=cohort['condition_order'],type_order=cohort['retained_types'])
        genes,_=choose_genes(training,**baseline['gene_selection'])
        for state,condition in enumerate(cohort['condition_order']):
            raw=training[:,state][:,genes,:]+baseline['reference_pseudocount'];ref=np.transpose(raw/raw.sum(axis=1,keepdims=True),(1,2,0))
            observed,truth=observed_pool(kang_counts,[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in cohort['retained_types']],genes)
            key=donor+'|'+condition;old=kang_parent[key]
            if not np.array_equal(genes,old['audit']['selected_gene_positions']):raise ValueError('Original discovery gene panel required')
            result.append(_case('kang',key,donor,condition,cohort['retained_types'],observed,truth,ref,old,genes,audit))
    donors,labels=[baron_meta[key].astype(str).to_numpy() for key in ['donor','cell_type']]
    if sorted(set(donors))!=baron_plan['donors'] or set(baron_meta['condition'])!={'unpaired_baseline'}:raise ValueError('Original unpaired independent source axes required')
    for donor in baron_plan['donors']:
        ref,genes,audit=training_reference(baron_counts,donors,labels,held_out=donor,types=baron_plan['types'],**baron_plan['gene_selection'],pseudocount=baron_plan['reference_pseudocount'])
        observed,truth=observed_pool(baron_counts,[np.flatnonzero((donors==donor)&(labels==label)) for label in baron_plan['types']],genes)
        key=donor+'|unpaired_baseline';old=baron_parent[key]
        if not np.array_equal(genes,old['audit']['selected_gene_positions']) or not np.allclose(ref,old['audit']['reference'],rtol=0,atol=1e-14):raise ValueError('Original pancreas reference/panel required')
        result.append(_case('baron',key,donor,'unpaired_baseline',baron_plan['types'],observed,truth,ref,old,genes,audit))
    return result


def _case(dataset,key,donor,condition,types,observed,truth,reference,parent,genes,audit):
    old=parent['case']
    if old['types']!=types or old['observed_UMIs']!=int(observed.sum()) or not np.array_equal(old['UMI_source_truth'],truth['UMI_source_proportions']):raise ValueError('Original observed UMI-source pool and target required')
    return {'dataset':dataset,'case_id':key,'donor':donor,'condition':condition,'types':types,'observed':observed,
        'reference':reference,'truth':truth['UMI_source_proportions'],'genes':genes,'training_audit':audit,'parent_free_fit':parent['free']}
