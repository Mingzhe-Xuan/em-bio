"""Frozen original panels; bootstrap multiplicities never expose scoring truth."""
from dataclasses import dataclass
import hashlib,json
from pathlib import Path
import numpy as np
from scipy import sparse
from emfm.evaluation.count_supported_programs.inputs import source_reference
from .design import checked_multiplicity


@dataclass(frozen=True)
class InferenceCase:
    dataset:str
    case_id:str
    query_donor:str
    condition:str
    types:tuple
    observed:np.ndarray
    source_donors:tuple
    source_by_type:tuple
    reference_pseudocount:float
    pooled_pseudocount:float


def bootstrap_reference(case,donors,multiplicity,*,minimum_training_donors=2):
    checked_multiplicity(donors,multiplicity)
    if (case.query_donor not in donors or multiplicity[case.query_donor]<1
            or len(set(case.source_donors))!=len(case.source_donors)
            or set(case.source_donors)!=set(donors)-{case.query_donor}):
        raise ValueError('Complete actual training identities and a present query donor wholly excluded required')
    counts=[np.asarray(x,float) for x in case.source_by_type];y=np.asarray(case.observed)
    if (y.ndim!=1 or not len(y) or not np.isfinite(y).all() or np.any(y<0) or np.any(y!=np.rint(y)) or y.sum()<=0
            or len(counts)!=len(case.types) or len(set(case.types))!=len(case.types) or len(counts)<2
            or not np.isfinite([case.reference_pseudocount,case.pooled_pseudocount]).all()
            or min(case.reference_pseudocount,case.pooled_pseudocount)<=0):
        raise ValueError('Original supported integer observation, type axis and positive fixed smoothing required')
    for x in counts:
        if x.shape!=(len(y),len(case.source_donors)) or not np.isfinite(x).all() or np.any(x<0) or np.any(x!=np.rint(x)) or np.any(x.sum(0)<=0):
            raise ValueError('Complete original gene-by-real-source integer reference counts required')
    retained=[d for d in case.source_donors if multiplicity[d]>0]
    if len(retained)<minimum_training_donors:raise ValueError('Insufficient distinct real training donors; duplicate copies do not repair support')
    index=np.repeat(np.arange(len(case.source_donors)),[multiplicity[d] for d in case.source_donors])
    weighted=[x[:,index].copy() for x in counts]
    reference,_=source_reference(weighted,[case.reference_pseudocount]*len(weighted))
    pooled=np.column_stack([x.sum(axis=1)+case.pooled_pseudocount for x in weighted]);pooled/=pooled.sum(axis=0)
    physical=[case.source_donors[i] for i in index]
    if case.query_donor in physical:raise AssertionError('A bootstrap copy leaked the original query donor')
    return reference,weighted,pooled,{'original_query_donor':case.query_donor,'all_query_identity_copies_excluded':True,
        'distinct_real_training_donors':retained,'source_column_original_identities':physical,
        'empirical_training_multiplicities':{d:multiplicity[d] for d in case.source_donors},
        'copies_are_empirical_likelihood_weights_not_independent_donors':True}


def load_cases(main,bundle,index,external,settings,model_plan,dataset):
    main,bundle,external=Path(main),Path(bundle),Path(external)
    originals=json.loads((main/'cases.json').read_text());expected=settings['datasets']
    if len(originals)!=sum(len(v['donors'])*v['conditions_per_donor'] for v in expected.values()):
        raise ValueError('All twenty original biological cases required')
    by_key={(r['dataset'],r['case_id']):r for r in originals}
    if len(by_key)!=len(originals):raise ValueError('Unique original biological case identities required')
    predictions={}
    for line in (main/'predictions.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['method']==settings['primary_method']:
            key=row['dataset'],row['case_id']
            if key in predictions:raise ValueError('Unique original primary prediction required')
            predictions[key]=row
    native_rows=json.loads((external/'folds.json').read_text())
    native={(r['dataset'],r['fold']):r for r in native_rows}
    if set(predictions)!=set(by_key) or len(native)!=len(native_rows) or set(native)!={(r['dataset'],r['fold']) for r in index}:
        raise ValueError('Complete unique original primary and comparator fold coverage required')
    chosen=[(i,c) for i,c in enumerate(originals) if c['dataset']==dataset];rule=expected[dataset]
    conditions={c['condition'] for _,c in chosen}
    if len(conditions)!=rule['conditions_per_donor'] or (rule.get('conditions') is not None and conditions!=set(rule['conditions'])):
        raise ValueError('Exactly the original paired/unpaired condition identities required')
    if {c['donor'] for _,c in chosen}!=set(rule['donors']):raise ValueError('All original cohort donors required')
    if {(c['donor'],c['condition']) for _,c in chosen}!={(d,t) for d in rule['donors'] for t in conditions}:
        raise ValueError('Every original donor/condition pairing required')
    cases=[]
    with np.load(main/'program-references.npz',allow_pickle=False) as saved:
        for position,c in chosen:
            key=dataset,c['case_id'];items=[r for r in index if (r['dataset'],r['fold'])==key]
            if len(items)!=1:raise ValueError('One exact original input fold required')
            item=items[0];audit=item['original_case_audit'];folder=bundle/item['directory']
            if (item['components']!=c['types'] or item['calibration_rows']!=0 or item['evaluation_rows']!=1
                    or audit['donor']!=c['donor'] or audit['condition']!=c['condition']
                    or c['donor'] in audit['source_donors']
                    or hashlib.sha256(np.asarray(c['genes'],dtype='<i8').tobytes()).hexdigest()!=audit['gene_positions_sha256']):
                raise ValueError('Original gene/type/target/whole-query-donor roles required')
            with np.load(folder/'input.npz',allow_pickle=False) as z:
                if z['queries'].shape!=(1,item['genes']) or len(z['calibration_labels']) or len(z['gene_ids'])!=item['genes']:
                    raise ValueError('One unchanged biological query, zero calibration labels and complete gene axis required')
                y=z['queries'][0].copy();types=z['source_types'].copy();groups=z['source_groups'].astype(str);original_pool=z['pooled_profile'].copy()
            x=sparse.load_npz(folder/'source-counts.npz');training=tuple(audit['source_donors'])
            if x.shape!=(len(types),len(y)) or len(groups)!=len(types) or set(groups)!=set(training) or set(types)!=set(range(len(c['types']))):
                raise ValueError('Exact actual reference-cell/source/type axes required')
            source=tuple(np.column_stack([np.asarray(x[(types==k)&(groups==d)].sum(0)).ravel() for d in training]) for k in range(len(c['types'])))
            inference=InferenceCase(dataset,c['case_id'],c['donor'],c['condition'],tuple(c['types']),y,training,source,
                model_plan['biological_reference_pseudocount'][dataset],item['pseudocount'])
            r,_,pool,_=bootstrap_reference(inference,rule['donors'],{d:1 for d in rule['donors']},minimum_training_donors=settings['minimum_training_donors'])
            prefix='case'+str(position);labels=saved[prefix+'_count'].copy()
            if not np.allclose(r,saved[prefix+'_reference'],atol=1e-14,rtol=0) or not np.allclose(pool,original_pool,atol=1e-14,rtol=0):
                raise ValueError('All-ones raw reference and original author pooled signature must replay')
            with np.load(folder/'evaluation.npz',allow_pickle=False) as z:truth=z['truth'].copy()
            if truth.shape!=(1,len(c['types'])) or not np.allclose(truth[0],c['truth'],atol=1e-12,rtol=0):
                raise ValueError('Unchanged original selected-panel RNA scoring truth required')
            p=predictions[key];n=native[key]
            if not p['converged'] or not n['qualified'] or p['prediction'] is None or n['method']!='emixed-rna':
                raise ValueError('Original complete primary and EMixed predictions required for replay')
            if p['types']!=c['types'] or p['donor']!=c['donor'] or p['condition']!=c['condition'] or not np.allclose(p['UMI_source_truth'],truth[0],atol=1e-12,rtol=0):
                raise ValueError('Original primary prediction identity/truth mismatch')
            with np.load(external/(item['directory']+'-predictions.npz'),allow_pickle=False) as z:
                if z['prediction'].shape!=truth.shape or list(z['ids'].astype(str))!=item['query_ids'] or not np.allclose(z['truth'],truth,atol=1e-12,rtol=0):
                    raise ValueError('Original author prediction identities/truth must match')
                emixed=z['prediction'][0].copy()
            for array in [inference.observed,*inference.source_by_type]:array.setflags(write=False)
            cases.append({'inference':inference,'truth':truth[0],'original_labels':labels,
                          'original_predictions':{settings['primary_method']:np.asarray(p['prediction']), 'emixed-rna':emixed},
                          'fixed_original_panel':True,'raw_reference_and_author_signature_replayed':True})
    return cases
