"""The unchanged external Provider on a full original fold, without answer cache."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.study import calibrated_prediction
from .telemetry import StageRecorder


def load_fold(directory,item):
    folder=Path(directory)/item['directory']
    with np.load(folder/'input.npz',allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files}
    source=sparse.load_npz(folder/'source-counts.npz')
    if (data['queries'].shape!=(len(item['query_ids']),item['genes'])
            or source.shape!=(item['source_measurements'],item['genes'])
            or len(data['calibration_labels'])!=item['calibration_rows']
            or len(item['query_ids'])!=item['calibration_rows']+item['evaluation_rows']):
        raise ValueError('Entire original source/calibration/query fold required for timing')
    pool=np.column_stack([np.asarray(source[data['source_types']==k].sum(axis=0)).ravel()+item['pseudocount']
        for k in range(len(item['components']))]);pool/=pool.sum(axis=0)
    np.testing.assert_allclose(pool,data['pooled_profile'],atol=1e-14,rtol=0)
    for value in data.values():value.setflags(write=False)
    return data,source


def run_provider(directory,item,method,provider_factory,*,mode,output,recorder=None,warm_repeats=5):
    if mode not in ['cold','warm'] or type(warm_repeats) is not int or warm_repeats!=5:
        raise ValueError('Explicit cold or five-repetition warm timing workload required')
    output=Path(output);recorder=StageRecorder() if recorder is None else recorder
    with recorder.stage('source_input_and_provider_initialization'):
        data,source=load_fold(directory,item);provider=provider_factory(method)
    seed=int.from_bytes(hashlib.sha256((str(provider.seed)+'|'+item['dataset']+'|'+item['fold']).encode()).digest()[:4],'big')
    metadata={**item,'source_groups':data['source_groups'],'gene_ids':data['gene_ids']}
    groups=[json.dumps(row.tolist(),separators=(',',':')) for row in data['calibration_labels']]
    calls=[];arrays={}
    count=1 if mode=='cold' else warm_repeats+1
    for i in range(count):
        label='cold_query' if mode=='cold' else ('warmup_query' if i==0 else 'warm_query_'+str(i))
        with recorder.stage(label):
            if getattr(provider,'batch_dependent',False):
                raw,eligible,detail,_=provider.infer(data['queries'].copy(),data['pooled_profile'],source,data['source_types'],seed,metadata)
            else:raw,eligible,detail,_=provider.infer(data['queries'].copy(),data['pooled_profile'],source,data['source_types'],seed)
            if method=='blade-source-panel-rna':
                from .stochastic import blade_contract
                import os
                arrays[label+'_native_conditional']=np.asarray(raw).copy()
                detail['timing_native_budget']=blade_contract(provider.author_root,int(os.environ.get('SLURM_CPUS_PER_TASK','0')))
                from emfm.evaluation.external_baselines.providers import source_cpm
                from emfm.evaluation.external_baselines.advanced import reference_moments
                from emfm.evaluation.external_baselines.readouts import conditional_to_full_rna
                _,variance,_=reference_moments(source,data['source_types'],len(item['components']),log_cpm=True)
                visible=np.all(variance>0,axis=1);mean,_=source_cpm(source,data['source_types'],len(item['components']))
                retained=mean[visible].sum(0)/mean.sum(0)
                raw=conditional_to_full_rna(raw,retained)
                detail['efficiency_original_panel_readout_applied']=True
                detail['source_mean_CPM_retained_fraction']=retained.tolist()
        raw=np.asarray(raw);eligible=np.asarray(eligible)
        if (raw.shape!=(len(item['query_ids']),len(item['components'])) or eligible.shape!=(len(raw),)
                or not np.isfinite(raw).all() or np.any(raw<0) or not np.allclose(raw.sum(axis=1),1,atol=1e-6,rtol=0)):
            raise ValueError('Full native output and eligibility axes required for efficiency')
        with recorder.stage(label+'_calibration'):
            predicted,gain=calibrated_prediction(item['dataset'],raw,data['calibration_labels'],groups)
        calls.append({'label':label,'qualified':bool(eligible.all()),'source_queries':len(raw),
            'calibration_rows':item['calibration_rows'],'evaluation_rows':item['evaluation_rows'],
            'new_native_inference_called':True,'answer_cache_used':False})
        arrays[label+'_raw']=raw.copy();arrays[label+'_prediction']=predicted.copy()
        (output/(label+'-author.json')).write_text(json.dumps(detail,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),indent=2))
    np.savez_compressed(output/'outputs.npz',**arrays,sample_ids=np.asarray(item['query_ids'][item['calibration_rows']:]))
    report={'method':method,'dataset':item['dataset'],'fold':item['fold'],'mode':mode,'calls':calls,
        'stages':recorder.records,'whole_original_fold':True,'query_truth_loaded':False,
        'warm_means_resident_process_inputs_and_provider':True,'native_per_call_reference_estimation_still_charged':True}
    from .environment import runtime_versions
    report['runtime_versions']=runtime_versions()
    (output/'timings.json').write_text(json.dumps(report,indent=2));return report
