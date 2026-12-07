"""Source-only independent-replicate mechanism test; never a query selector."""
import numpy as np
from emfm.models.count_supported_programs import source_prediction
from .fitting import prepare_count_programs, fitted_partition_model
from .inputs import source_reference


def validate_source_halves(halves, audit, plan, identity, *, smoothing, group_names=None,
                           evidence_weights_by_half=None):
    if halves is None or not audit['eligible']:
        return {'eligible':False, 'split_audit':audit, 'directions':[], 'query_truth_used':False}
    records=[]
    for training, validation in [('A','B'),('B','A')]:
        x=halves[training];other=halves[validation]
        r,common=source_reference(x,smoothing,group_names=group_names)
        try:
            parts,part_audit,fit=prepare_count_programs(r,x,plan,identity+'|'+training,
                                                       common_reference=common,
                                                       evidence_weights=None if evidence_weights_by_half is None else evidence_weights_by_half[training])
        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
            records.append({'direction':training+'->'+validation,'eligible':False,'error':str(exc)})
            continue
        scores={};fixed_parameters={}
        for key in ['common','type','count','count_random','one_group']:
            try:
                if key=='count':
                    if not fit['converged']:raise ValueError('Source count program fit failed')
                    model=fit;exposure=fit['exposures']
                else:
                    if key!='one_group' and key not in parts:raise ValueError('Source partition unavailable')
                    g=np.zeros(len(r),int) if key=='one_group' else parts[key]
                    model,exposure=fitted_partition_model(x,g,plan)
                scores[key]={'eligible':True,**source_prediction(other,model,training_exposures=exposure)}
                if key!='count':fixed_parameters[key]={'profiles':model['profiles'],'weights':model['weights'],'labels':model['labels'],'exposures':exposure}
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                scores[key]={'eligible':False,'error':str(exc)}
        records.append({'direction':training+'->'+validation,'eligible':all(v['eligible'] for v in scores.values()),
                        'scores':scores,'training_program_audit':part_audit,'training_count_fit':fit,
                        'training_partitions':parts,'fixed_partition_parameters':fixed_parameters})
    return {'eligible':len(records)==2 and all(r['eligible'] for r in records), 'split_audit':audit,
            'directions':records,'fixed_original_gene_panel':True,'gene_selection_was_not_split_nested':True,
            'query_truth_used':False,'used_to_select_query_method_or_parameters':False}


def validation_summary(records):
    """All directions and failed denominators; overlapping outer sources are not new donors."""
    metrics=[]
    for key in ['common','type','count','count_random','one_group']:
        selected=[d.get('scores',{}).get(key,{'eligible':False}) for r in records for d in r['directions']]
        complete=bool(selected) and all(s['eligible'] for s in selected)
        metrics.append({'partition':key,'directions':len(selected),'qualified_directions':sum(s['eligible'] for s in selected),
            'mean_hard_NLL_per_RNA':float(np.mean([s['hard_partition_NLL_per_RNA'] for s in selected])) if complete else None,
            'mean_type_equal_hard_NLL':float(np.mean([s['type_equal_hard_NLL'] for s in selected])) if complete else None})
    return {'source_units':len(records),'units_with_independent_validation':sum(bool(r['directions']) for r in records),
            'metrics':metrics,'query_method_selected':False,'new_independent_biological_donor_claim':False}
