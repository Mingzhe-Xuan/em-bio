"""Original biological M4 including reference learning and raw initialization."""
import json
from pathlib import Path
import numpy as np
from .statistical import load_fold
from .telemetry import StageRecorder


def original_sources(data,source,item):
    if item['dataset'] not in ['kang','baron'] or item['calibration_rows']!=0 or len(data['queries'])!=1:
        raise ValueError('One entire original biological source/query fold required')
    audit=item['original_case_audit'];donors=audit['source_donors'];k=len(item['components'])
    if (len(set(donors))!=len(donors) or audit['donor'] in donors
            or set(data['source_groups'].tolist())!=set(donors)):
        raise ValueError('Whole original query identity must be absent from all source rows')
    by_type=[];used=[]
    for kind in range(k):
        columns=[]
        for donor in donors:
            rows=np.flatnonzero((data['source_types']==kind)&(data['source_groups']==donor))
            if not len(rows):raise ValueError('Every real donor/type source pool required')
            columns.append(np.asarray(source[rows].sum(axis=0)).ravel());used.extend(rows.tolist())
        by_type.append(np.column_stack(columns))
    if sorted(used)!=list(range(source.shape[0])):raise ValueError('All and only actual source rows required')
    return by_type


def run_primary(directory,item,plan,*,mode,output,recorder=None):
    if mode not in ['cold','warm']:raise ValueError('Explicit cold or warm measurement required')
    from emfm.evaluation.count_supported_programs.inputs import source_reference
    from emfm.evaluation.count_supported_programs.fitting import prepare_count_programs,fit_case
    from emfm.models.template_gene_context import TemplateGeneContext
    from emfm.models.template_gene_context.ecme import fit_strict_free
    from emfm.models.shared_program_deconvolution import ProgramFitSettings
    output=Path(output);recorder=StageRecorder() if recorder is None else recorder
    with recorder.stage('source_input_reference_and_program_fit'):
        data,source=load_fold(directory,item);counts=original_sources(data,source,item)
        pc=plan['biological_reference_pseudocount'][item['dataset']]
        reference,_=source_reference(counts,[pc]*len(counts))
        parts,audit,learned=prepare_count_programs(reference,counts,plan,item['dataset']+'|'+item['fold'])
    if not learned['converged']:raise ValueError('Original source-program qualification required for valid timing')
    arrays={};calls=[]
    labels=['cold_query'] if mode=='cold' else ['warmup_query',*['warm_query_'+str(i) for i in range(1,6)]]
    for label in labels:
        with recorder.stage(label+'_raw_initialization'):
            raw=fit_strict_free(TemplateGeneContext(data['queries'][0],reference,np.empty((item['genes'],0))),
                settings=ProgramFitSettings(**plan['fit_settings']))
        with recorder.stage(label):
            result=fit_case(data['queries'][0],reference,'shared_count4',parts,plan,raw_joint=raw['joint_weights'])
        q=np.asarray(result['weights'],float)[None,:]
        if q.shape!=(1,len(item['components'])) or not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(1),1,atol=1e-6,rtol=0):
            raise ValueError('Entire original type simplex required')
        arrays[label+'_prediction']=q.copy();calls.append({'label':label,'qualified':bool(result['converged']),
            'new_native_inference_called':True,'raw_initialization_recomputed':True,'answer_cache_used':False})
    np.savez_compressed(output/'outputs.npz',**arrays,sample_ids=np.asarray(item['query_ids']))
    report={'method':'shared_count4','dataset':item['dataset'],'fold':item['fold'],'mode':mode,
        'stages':recorder.records,'calls':calls,'query_truth_loaded':False,'whole_original_fold':True,
        'source_programs_resident_only_in_warm_queries':True,'source_program_sizes':np.bincount(parts['count']).tolist()}
    from .environment import runtime_versions
    report['runtime_versions']=runtime_versions()
    (output/'timings.json').write_text(json.dumps(report,indent=2));return report
