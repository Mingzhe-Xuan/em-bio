"""Reconstruct and replay original source/query axes before generating changes."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from emfm.evaluation.count_supported_programs.inputs import source_reference
from emfm.evaluation.program_evidence.study import aggregate_sources
from emfm.evaluation.program_evidence.statistics import expression_strata
from emfm.models.program_profile import ProgramProfile
from .inference import InferenceContext


def load_case(parents,index,counts,metadata,settings,donor,cohort,fields,*,pseudocount):
    main=parents['main-biology']
    cases=json.loads((main/'cases.json').read_text())
    chosen=[(i,c) for i,c in enumerate(cases) if c['dataset']=='kang' and c['donor']==donor
            and c['condition']==settings['paired_conditions'][0]]
    if len(chosen)!=1:raise ValueError('Exactly one original control case for this whole held-out donor required')
    position,case=chosen[0]
    matches=[f for f in index if f['dataset']=='kang' and f['fold']==case['case_id']]
    if len(matches)!=1:raise ValueError('Unique original external input fold required')
    item=matches[0];audit=item['original_case_audit']
    if (item['components']!=case['types'] or item['calibration_rows']!=0 or item['evaluation_rows']!=1
            or audit['donor']!=donor or audit['condition']!=case['condition']
            or hashlib.sha256(np.asarray(case['genes'],dtype='<i8').tobytes()).hexdigest()!=audit['gene_positions_sha256']):
        raise ValueError('Frozen gene/type/donor/condition and information roles required')
    training=[d for d in cohort['donors'] if d!=donor]
    if training!=audit['source_donors']:raise ValueError('Original ordered whole-donor source exclusion required')
    source,control,summed=aggregate_sources(counts,metadata,fields,case,training)
    stimulated=np.column_stack([summed(donor,settings['paired_conditions'][1],label) for label in case['types']])
    reference,_=source_reference(source,[pseudocount]*len(source))
    with np.load(main/'program-references.npz',allow_pickle=False) as saved:
        prefix='case'+str(position)
        if not np.allclose(reference,saved[prefix+'_reference'],atol=1e-14,rtol=0):
            raise ValueError('Original full source reference replay failed')
        parts={name:saved[prefix+'_'+name].copy() for name in ('count','count_random')}
    traces=[]
    with gzip.open(main/'fit-traces.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line)
            if r['dataset']=='kang' and r['case_id']==case['case_id'] and r['method']=='shared_count4':traces.append(r)
    if len(traces)!=1 or not traces[0]['fit']['converged']:
        raise ValueError('Original qualified main query fit required for replay')
    original=traces[0]['fit'];replay=ProgramProfile(control.sum(axis=1),reference,parts['count']).evaluate(original['pre_response_component_weights'])
    if (not np.allclose(replay['group_amplitudes'],original['group_amplitudes'],atol=1e-10,rtol=0)
            or not np.allclose(replay['type_RNA_weights'],original['weights'],atol=1e-10,rtol=0)):
        raise ValueError('Original query amplitude and RNA target readout must replay')
    folder=parents['input-bundle']/item['directory']
    with np.load(folder/'input.npz',allow_pickle=False) as z:
        if (not np.array_equal(z['queries'],control.sum(axis=1)[None,:])
                or set(z['source_groups'].astype(str))!=set(training)):
            raise ValueError('Identical original control observation and training source roles required')
        pooled=z['pooled_profile'].copy();types=z['source_types'].copy();groups=z['source_groups'].copy();gene_ids=z['gene_ids'].copy()
    source_cells=sparse.load_npz(folder/'source-counts.npz')
    for k,x in enumerate(source):
        for d,name in enumerate(training):
            observed=np.asarray(source_cells[(types==k)&(groups==name)].sum(axis=0)).ravel()
            if not np.array_equal(observed,x[:,d]):
                raise ValueError('External methods must receive the same actual source cells')
    raw_truth=control.sum(axis=0)/control.sum()
    if not np.allclose(raw_truth,case['truth'],atol=1e-12,rtol=0):
        raise ValueError('Original observed control panel RNA truth must replay')
    source_all=np.column_stack(source)
    strata=expression_strata((source_all/source_all.sum(axis=0)).mean(axis=1),
                             (source_all>0).mean(axis=1),bins=settings['strata_bins'])
    context=InferenceContext(reference,parts,pooled,source_cells,types,groups,gene_ids)
    return case,context,control,stimulated,raw_truth,strata,{
        'original_case':case['case_id'],'original_reference_and_main_fit_replayed':True,
        'whole_query_donor_excluded':True,'training_donors':training,
        'source_cells_replayed':True,'types':case['types'],'gene_positions_sha256':audit['gene_positions_sha256'],
        'generator_counts_never_given_to_fitter':True}
