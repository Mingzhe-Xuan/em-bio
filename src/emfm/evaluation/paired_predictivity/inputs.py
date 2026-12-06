"""Original Kang panels/observed pools, grouped into true donor pairs."""
import hashlib
import numpy as np
from emfm.data.program_benchmark import paired_training_counts,choose_genes,observed_pool
from emfm.models.template_gene_context import TemplateGeneContext


def prepare_paired_cases(counts,metadata,baseline,cohort,parent):
    fields=baseline['metadata_fields'];missing=metadata[fields['type']].isna().to_numpy()
    if missing.sum()!=baseline['missing_type_policy']['expected_excluded_cells']:raise ValueError('Exact original missing-type exclusion required')
    counts=counts[~missing];metadata=metadata.loc[~missing].reset_index(drop=True)
    donors,conditions,labels=[metadata[fields[key]].astype(str).to_numpy() for key in ['donor','condition','type']]
    states=cohort['condition_order'];types=cohort['retained_types']
    if len(states)!=2 or len(set(states))!=2 or sorted(set(donors))!=cohort['donors'] or set(conditions)!=set(states):raise ValueError('Original paired donor/state axes required')
    result=[]
    for donor in cohort['donors']:
        training,audit=paired_training_counts(counts,donors,conditions,labels,held_out=donor,condition_order=states,type_order=types)
        genes,_=choose_genes(training,**baseline['gene_selection']);target=[];cell_audits=[];replays=[]
        if donor in audit['training_donors']:raise ValueError('Whole query donor excluded in both states')
        for state,condition in enumerate(states):
            indices=[np.flatnonzero((donors==donor)&(conditions==condition)&(labels==label)) for label in types]
            groups=[counts[index][:,genes].tocsr() for index in indices];observed,truth=observed_pool(counts,indices,genes)
            smoothed=training[:,state][:,genes,:]+baseline['reference_pseudocount'];reference=np.transpose(smoothed/smoothed.sum(axis=1,keepdims=True),(1,2,0))
            old=parent[donor+'|'+condition]
            if (old['case']['types']!=types or old['case']['observed_UMIs']!=int(observed.sum())
                    or not np.array_equal(old['case']['UMI_source_truth'],truth['UMI_source_proportions'])):raise ValueError('Original observed pool and UMI truth must replay')
            if not np.array_equal(genes,old['audit']['selected_gene_positions']) or not np.allclose(reference.mean(axis=2),old['audit']['mean_reference'],rtol=0,atol=1e-14):raise ValueError('Original training panel/reference must replay')
            model=TemplateGeneContext(observed,reference,np.empty((len(genes),0)));joint=np.asarray(old['free']['joint_weights']).reshape(-1)
            answer=model.evaluate(joint,np.empty(0))
            if abs(answer['negative_log_score_per_read']-old['free']['negative_log_score_per_read'])>1e-10 or not np.allclose(model.type_fractions(joint),old['free']['weights'],rtol=0,atol=1e-10):raise ValueError('Original free NLL and type marginals must replay')
            if not np.array_equal(sum((np.asarray(m.sum(axis=0)).ravel() for m in groups)),observed):raise ValueError('Whole target cells must replay observed pool')
            replays.append(True);target.append(groups);cell_audits.append({'state':condition,'types':[{'type':label,'cells':len(index),'filtered_row_indices_sha256':hashlib.sha256(np.asarray(index,dtype='<i8').tobytes()).hexdigest()} for label,index in zip(types,indices)]})
        result.append({'case_id':donor,'donor':donor,'states':states,'types':types,'genes':genes,'training_counts':np.transpose(training[:,:,genes,:],(1,2,3,0)),
            'training_donors':audit['training_donors'],'target_cells':target,'target_cell_audits':cell_audits,'all_original_replays':all(replays),'oracle':True})
    return result
