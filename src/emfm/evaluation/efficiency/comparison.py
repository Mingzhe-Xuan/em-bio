"""Fixed workload, strict output replay, and complete-only efficiency summaries."""
import numpy as np


def first_original_folds(index,datasets):
    if len(set((r['dataset'],r['fold']) for r in index))!=len(index):raise ValueError('Unique complete original fold axes required')
    chosen=[]
    for dataset in datasets:
        rows=[r for r in index if r['dataset']==dataset]
        if not rows:raise ValueError('Every fixed workload dataset required')
        chosen.append(rows[0])
    return chosen


def replay_outputs(report,arrays,expected,*,atol,rtol):
    if report.get('query_truth_loaded') is not False or not report.get('whole_original_fold'):
        raise ValueError('Whole original query-blind workload required')
    calls=report['calls'];labels=[x['label'] for x in calls]
    required=['cold_query'] if report['mode']=='cold' else (['cold_query'] if 'cold_query' in labels else [])+['warmup_query',*['warm_query_'+str(i) for i in range(1,6)]]
    if labels!=required or not all(x['new_native_inference_called'] and not x['answer_cache_used'] for x in calls):
        raise ValueError('All actual scheduled native calls and five new warm outputs required')
    if not all(c['qualified']==expected['qualified'] for c in calls):raise ValueError('Original eligibility flags must replay')
    np.testing.assert_array_equal(arrays['sample_ids'],expected['sample_ids'])
    errors={}
    for call in labels:
        for readout,value in expected['predictions'].items():
            key=call+'_prediction'+('__'+readout if readout else '')
            if key not in arrays:
                # LoRA warm returns its deployed selected head, not a second frozen diagnostic head.
                if readout=='native-frozen-ridge' and call!='cold_query':continue
                raise ValueError('All original fixed and selected readout predictions required')
            live=np.asarray(arrays[key]);target=np.asarray(value)
            if live.shape!=target.shape or not np.isfinite(live).all():raise ValueError('Exact finite original prediction axes required')
            np.testing.assert_allclose(live,target,atol=atol,rtol=rtol)
            errors[key]=float(np.max(np.abs(live-target)))
    return {'prediction_replay_passed':True,'original_qualified':expected['qualified'],
        'valid_efficiency_observation':bool(expected['qualified']),'maximum_absolute_errors':errors,
        'atol':atol,'rtol':rtol}


def selection_signature(selection):
    """Only discrete hyperparameters/views; validation scores are also saved raw."""
    if isinstance(selection,dict):
        return {k:selection_signature(v) for k,v in selection.items()
            if k not in ['validation_macro_mse','training_read_fraction_mse','training_loss_last_batch',
                'training_macro_raw_mse','choices','ridge_choices']}
    if isinstance(selection,list):return [selection_signature(v) for v in selection]
    return selection


def summarize_timings(rows,expected_cold=5):
    groups={}
    for row in rows:groups.setdefault((row['method'],row['dataset'],row['fold']),[]).append(row)
    results=[]
    for key,records in groups.items():
        cold=[r for r in records if r['mode']=='cold'];warm=[r for r in records if r['mode']=='warm']
        complete=(len(cold)==expected_cold and len(warm)==1 and all(r.get('accepted',False) for r in records))
        wall=[r['process']['wall_seconds_including_process_startup'] for r in cold]
        queries=[];gpu_alloc=[];gpu_reserved=[];rss=[]
        for row in records:
            if row.get('report'):
                stages=row['report']['stages']
                gpu_alloc.extend(s['peak_cuda_allocated_bytes'] for s in stages if s.get('peak_cuda_allocated_bytes') is not None)
                gpu_reserved.extend(s['peak_cuda_reserved_bytes'] for s in stages if s.get('peak_cuda_reserved_bytes') is not None)
                if row['mode']=='warm':
                    for i in range(1,6):
                        parts=[s for s in stages if s['stage'] in ['warm_query_'+str(i),'warm_query_'+str(i)+'_raw_initialization','warm_query_'+str(i)+'_calibration']]
                        if not parts or any(not p['complete'] for p in parts):complete=False
                        else:queries.append(sum(p['wall_seconds'] for p in parts))
            value=row['process'].get('sampled_process_tree_peak_RSS_bytes')
            if value is None:complete=False
            else:rss.append(value)
        complete=complete and len(queries)==5
        query_seconds=float(sum(queries)) if complete else None
        query_rate=(len(queries)/query_seconds if complete and np.isfinite(query_seconds)
                    and query_seconds>0 else None)
        results.append(dict(method=key[0],dataset=key[1],fold=key[2],complete=bool(complete),cold_records=len(cold),warm_records=len(warm),
            cold_full_pipeline_seconds_median=float(np.median(wall)) if complete else None,
            cold_full_pipeline_seconds_range=[min(wall),max(wall)] if complete else None,
            warm_query_seconds_median=float(np.median(queries)) if complete else None,
            warm_query_seconds_range=[min(queries),max(queries)] if complete else None,
            sampled_process_tree_peak_RSS_bytes=max(rss) if complete else None,
            peak_cuda_allocated_bytes=max(gpu_alloc) if complete and gpu_alloc else None,
            peak_cuda_reserved_bytes=max(gpu_reserved) if complete and gpu_reserved else None,
            warm_timed_queries=len(queries) if complete else None,
            warm_query_stage_seconds_total=query_seconds,
            warm_serial_queries_per_second=query_rate,
            successful_subset_median_produced=False,independent_biological_replicates=False))
    return results
