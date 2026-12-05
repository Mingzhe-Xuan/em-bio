"""Literal original flow-observable linkage and subject-disjoint prospective roles."""
import hashlib
import numpy as np


def identifier_hash(values):
    return hashlib.sha256('\n'.join(sorted(values)).encode()).hexdigest()


def audit_original_flow_link(sample_ids,target_names,values,metadata,plan):
    ids=list(sample_ids);names=list(target_names);x=np.asarray(values,dtype=float)
    targets=plan['targets'];fields=plan['original_metadata_flow_fields'];expected=plan['expected_counts']
    if (len(ids)!=expected['paired_subjects'] or len(set(ids))!=len(ids) or not all(isinstance(s,str) and s.strip() for s in ids)
            or len(names)!=len(targets) or len(set(names))!=len(names) or set(names)!=set(targets)
            or x.shape!=(len(ids),len(names)) or not np.isfinite(x).all() or np.any((x<0)|(x>1))
            or identifier_hash(ids)!=plan['expected_facs_id_sha256'] or len(metadata)!=expected['rna_samples']
            or len(fields)!=len(targets) or len(set(fields))!=len(fields)):
        raise ValueError('Exact unique finite original observable axes, IDs and metadata rows required')
    by_id={r['GSM_rna']:r for r in metadata};subjects=[r['Subject'] for r in metadata]
    if (len(by_id)!=len(metadata) or len(set(subjects))!=len(metadata) or any(not isinstance(s,str) or not s.strip() for s in subjects)
            or identifier_hash(list(by_id))!=plan['expected_rna_id_sha256'] or not set(ids)<=set(by_id)
            or set(by_id)-set(ids)!=set(plan['unpaired_rna_excluded_from_supervised_evaluation'])):
        raise ValueError('Complete literal GSM and unique original Subject linkage required')
    target=np.asarray([[float(by_id[s][field]) for field in fields] for s in ids],dtype=float)/100
    if not np.isfinite(target).all() or np.any((target<0)|(target>1)):
        raise ValueError('Every paired original percentage must be observed in[0,100], never imputed')
    if (plan['target_gate']['processed_facs_equals_original_metadata_divided_by']!=100
            or plan['target_gate']['absolute_tolerance']!=1e-12):
        raise ValueError('Exact prospective unit and equality tolerance required')
    x=x[:,[names.index(t) for t in targets]];delta=np.abs(x-target);matched=delta<=1e-12
    report={'original_percent_link_verified':bool(matched.all()),'paired_subjects':len(ids),'targets':targets,
            'unique_original_subjects':len(set(subjects)),'missing_RNA_without_flow':plan['unpaired_rna_excluded_from_supervised_evaluation'],
            'maximum_absolute_difference':float(delta.max()),'mismatched_scalar_readouts':int((~matched).sum()),
            'per_target_maximum_absolute_difference':dict(zip(targets,delta.max(axis=0).tolist())),
            'sample_id_sha256':identifier_hash(ids),'scope':'Original recorded observables only. No normalization, imputation, model fit, gate-denominator or leaf-cell-fraction certification.'}
    return report,{s:by_id[s]['Subject'] for s in ids}


def prospective_donor_roles(sample_to_subject,plan):
    ids=list(sample_to_subject);subjects=list(sample_to_subject.values());outer=plan['outer_split'];inner=plan['inner_split']
    if len(set(subjects))!=len(subjects) or len(set(ids))!=len(ids) or not ids:
        raise ValueError('One unique original Subject per RNA sample required')
    ordered=sorted(ids,key=lambda s:hashlib.sha256((outer['namespace']+sample_to_subject[s]).encode()).hexdigest())
    folds=[]
    for i in range(outer['folds']):
        query=ordered[i::outer['folds']];train=[s for s in ordered if s not in set(query)]
        if len(query)!=outer['expected_query_subjects_per_fold'] or len(train)!=plan['label_budget']['primary']:
            raise ValueError('Exact prospective complete donor fold sizes required')
        budget_order=sorted(train,key=lambda s:hashlib.sha256((plan['label_budget']['namespace']+sample_to_subject[s]).encode()).hexdigest())
        budgets=[]
        for budget in [*plan['label_budget']['secondary'],plan['label_budget']['primary']]:
            if type(budget) is not int or not inner['folds']<=budget<=len(train):raise ValueError('Feasible declared within-training label budget required')
            selected=budget_order[:budget];inside=sorted(selected,key=lambda s:hashlib.sha256((inner['namespace']+sample_to_subject[s]).encode()).hexdigest())
            partitions=[]
            for j in range(inner['folds']):
                validation=inside[j::inner['folds']];fitting=[s for s in inside if s not in set(validation)]
                partitions.append({'training':fitting,'validation':validation})
            budgets.append({'subjects_with_observed_labels':budget,'selected_ids':selected,'inner':partitions})
        folds.append({'fold':'donor-'+str(i),'query':query,'all_training':train,'label_budgets':budgets})
    return folds
