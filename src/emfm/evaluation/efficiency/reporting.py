"""Read-only, complete-design timing tables and same-query accuracy diagnostics."""
import csv
import json
from pathlib import Path
import numpy as np
from .comparison import summarize_timings


def trial_key(row):
    return tuple(row[k] for k in ['method','dataset','fold','mode','repeat'])


def validate_design(config,rows,schedule,settings):
    from .original316 import validate_timing_declaration
    validate_timing_declaration(config['methods'],config)
    if (config.get('diagnostic_only') is not False
            or config.get('evaluation_truth_loaded_by_workers') is not False
            or config.get('serialized_within_same_allocation') is not True
            or not config.get('complete_prior_diagnostic_proof')):
        raise ValueError('Actual query-blind formal profiling with complete prior diagnostics required')
    methods=config['methods'];folds=config['workloads'];repeats=settings['cold_repeats']
    if (repeats!=5 or settings['warm_repeats']!=5 or len(methods)!=len(set(methods))
            or len(folds)!=len(settings['datasets'])
            or [f['dataset'] for f in folds]!=settings['datasets']
            or any(f['calibration_rows']!=0 or f['evaluation_rows']!=1 for f in folds)):
        raise ValueError('All fixed original first-fold workloads and five cold/five warm calls required')
    expected={(m,f['dataset'],f['fold'],mode,i) for m in methods for f in folds
              for mode,indices in [('cold',range(5)),('warm',[0])] for i in indices}
    proof=config['complete_prior_diagnostic_proof']
    if (proof.get('complete_declared_diagnostic_coverage') is not True
            or proof.get('method_query_pairs')!=len(methods)*len(folds)
            or proof.get('successful_subset_used') is not False):
        raise ValueError('Every formal method/workload requires its complete prior diagnostic proof')
    for name,records in [('schedule',schedule),('measurements',rows)]:
        keys=[trial_key(r) for r in records]
        if len(keys)!=len(expected) or set(keys)!=expected:
            raise ValueError('Complete unique formal '+name+' required; no successful subset')
    if [trial_key(r) for r in rows]!=[trial_key(r) for r in schedule]:
        raise ValueError('Actual observations must preserve the frozen randomized schedule')
    if len(set(r['trial'] for r in rows))!=len(rows):raise ValueError('Distinct fresh trial outputs required')
    for position,row in enumerate(rows):
        if row['trial']!='trial-'+str(position).zfill(4):raise ValueError('Exact owned trial path required')
        if not row['accepted']:continue
        if not row['process']['complete'] or row['process'].get('exit_code')!=0 or row['process'].get('timed_out') is not False:
            raise ValueError('Accepted timing cannot represent a failed process')
        report=row['report'];proof=row['replay']
        if row['method']=='geneformer-original316|frozen':
            from .original316 import PROFILE,VIEWS
            if (report.get('native_extension_profile')!=PROFILE
                    or report.get('native_extension_model_directory')!=config['native_extension_model_directory']
                    or report.get('native_model_loading',{}).get('variant')!='Geneformer-V2-316M'
                    or set(report.get('all_fixed_views_retained',[]))!=VIEWS):
                raise ValueError('Original316 native model and every fixed view must remain in measured calls')
        if (report.get('query_truth_loaded') is not False or report.get('whole_original_fold') is not True
                or report['mode']!=row['mode'] or report['method']!=row['method']
                or report['dataset']!=row['dataset'] or report['fold']!=row['fold']
                or not proof.get('valid_efficiency_observation')):
            raise ValueError('Accepted timing must retain original query-blind workload and validation')
        deterministic=proof.get('prediction_replay_passed') is True
        stochastic=(row['method']=='blade-source-panel-rna'
                    and proof.get('stochastic_contract_and_RNA_readout_verified') is True)
        state_refit=(row['method'] in ['state100m|lora','state600m|lora'] and config.get('explicit_state_lora_stochastic_profile') is True
            and proof.get('state_lora_budget_and_native_readout_verified') is True
            and proof.get('original_independent_refit_probe_verified') is True)
        if not (deterministic or stochastic or state_refit):raise ValueError('Original numeric or explicit source-verified refit contract proof required')
        labels=[r['label'] for r in report['calls']]
        expected_labels=(['cold_query'] if row['mode']=='cold' else
                         (['cold_query'] if 'cold_query' in labels else [])+['warmup_query',*['warm_query_'+str(i) for i in range(1,6)]])
        if labels!=expected_labels or not all(c['qualified'] and c['new_native_inference_called']
                and c['answer_cache_used'] is False for c in report['calls']):
            raise ValueError('Every accepted scheduled call must be qualified and recomputed')
        if not report['stages'] or any(not s['complete'] or not np.isfinite(s['wall_seconds'])
                or s['wall_seconds']<0 for s in report['stages']):
            raise ValueError('Complete finite stage measurements required')
    return expected


def score_same_query(arrays,truth,ids,method):
    np.testing.assert_array_equal(arrays['sample_ids'],ids)
    target=np.asarray(truth,float)
    readout='native-inner-selected' if '|' in method else ''
    prediction=np.asarray(arrays['cold_query_prediction'+('__'+readout if readout else '')],float)
    if (target.ndim!=2 or target.shape[0]!=1 or target.shape!=prediction.shape
            or not np.isfinite(target).all() or not np.isfinite(prediction).all()
            or np.any(target<0) or np.any(prediction<0)
            or not np.allclose(target.sum(1),1,atol=1e-6,rtol=0)
            or not np.allclose(prediction.sum(1),1,atol=1e-6,rtol=0)):
        raise ValueError('Same original single-query finite RNA simplexes required')
    return float(np.sqrt(np.mean((prediction-target)**2))),readout or 'original-task-prediction'


def collect(folder,config,rows,schedule,settings,truths):
    folder=Path(folder);validate_design(config,rows,schedule,settings)
    summaries=summarize_timings(rows,expected_cold=5);accuracy=[];stages=[]
    for result in summaries:
        key=tuple(result[k] for k in ['method','dataset','fold'])
        records=[r for r in rows if tuple(r[k] for k in ['method','dataset','fold'])==key]
        invalid=[r for r in records if not r['accepted']]
        result['invalid_blocks']=len(invalid)
        result['validation']='BLADE-source-budget-RNA-contract' if key[0]=='blade-source-panel-rna' else 'strict-original-prediction-and-selection-replay'
        if key[0] in ['state100m|lora','state600m|lora'] and config.get('explicit_state_lora_stochastic_profile') is True:
            result['validation']='State-original-refit-budget-and-fixed-checkpoint-inference-contract'
        result['accuracy_readout']='native-inner-selected' if '|' in key[0] else 'original-task-prediction'
        result['fixed_views_share_full_pipeline_cost']='|' in key[0]
        if '|' not in key[0]:result['peak_cuda_allocated_bytes']=result['peak_cuda_reserved_bytes']=None
        result['cold_same_query_RMSE_median']=result['cold_same_query_RMSE_range']=None
        result['failure_reasons']=list(dict.fromkeys(r.get('replay_error') or
            ('process incomplete: '+str(r['process'].get('exit_code'))) if not r['process']['complete'] else
            r.get('replay_error') or 'original unqualified or stage/resource validation incomplete' for r in invalid))
        if not result['complete']:continue
        scores=[]
        for row in records:
            if row['mode']=='cold':
                with np.load(folder/row['trial']/'worker/outputs.npz',allow_pickle=False) as z:
                    value,readout=score_same_query(z,truths[key[1]]['truth'],truths[key[1]]['ids'],key[0])
                scores.append(value)
                accuracy.append(dict(method=key[0],dataset=key[1],fold=key[2],repeat=row['repeat'],readout=readout,
                    same_query_RMSE=value,cold_seconds=row['process']['wall_seconds_including_process_startup'],
                    population_uncertainty=False))
            for stage in row['report']['stages']:
                stages.append(dict(method=key[0],dataset=key[1],fold=key[2],mode=row['mode'],repeat=row['repeat'],
                    stage=stage['stage'],wall_seconds=stage['wall_seconds'],
                    peak_cuda_allocated_bytes=stage.get('peak_cuda_allocated_bytes'),
                    peak_cuda_reserved_bytes=stage.get('peak_cuda_reserved_bytes')))
        result['cold_same_query_RMSE_median']=float(np.median(scores))
        result['cold_same_query_RMSE_range']=[min(scores),max(scores)]
    summary=dict(methods=len(config['methods']),workloads=len(config['workloads']),scheduled_blocks=len(rows),
        complete_method_workloads=sum(r['complete'] for r in summaries),expected_method_workloads=len(summaries),
        accepted_blocks=sum(r['accepted'] for r in rows),successful_subset_medians=False,
        cold_means_fresh_process_not_disk_cache_flush=True,same_query_accuracy_not_full_benchmark_macro=True,
        repetitions_are_not_independent_biological_units=True,unavailable_methods=config['unavailable_methods'])
    return summaries,accuracy,stages,summary


def write_tables(output,results,accuracy,stages,summary):
    output=Path(output)
    for name,value in [('efficiency-results.json',results),('same-query-accuracy.json',accuracy),('summary.json',summary)]:
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False))
    for name,rows in [('efficiency-results.tsv',results),('same-query-accuracy.tsv',accuracy),('stage-costs.tsv',stages)]:
        with (output/name).open('w',newline='') as stream:
            if not rows:continue
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)


def plot_results(output,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);paths=[]
    for dataset in ['kang','baron']:
        records=[r for r in results if r['dataset']==dataset];valid=[r for r in records if r['complete']]
        if not valid:continue
        figure,axes=plt.subplots(1,3,figsize=(14,max(5,.3*len(records))))
        for ax,field,title in zip(axes,['cold_full_pipeline_seconds_median','warm_query_seconds_median','sampled_process_tree_peak_RSS_bytes'],
                                 ['Cold full source fit + first query (s)','Resident fresh query (s)','Sampled process-tree RSS (GiB)']):
            for i,r in enumerate(records):
                if not r['complete']:ax.text(.02,i,'CENSORED',transform=ax.get_yaxis_transform(),fontsize=7,color='0.5');continue
                value=r[field]/2**30 if field.endswith('_bytes') else r[field]
                if field.endswith('_median'):
                    bounds=r[field.replace('_median','_range')]
                    ax.errorbar(value,i,xerr=[[max(0,value-bounds[0])],[max(0,bounds[1]-value)]],fmt='o',markersize=4,color='#2277aa')
                else:ax.plot(value,i,'o',markersize=4,color='#2277aa')
            ax.set_xscale('log');ax.set_yticks(range(len(records)));ax.invert_yaxis();ax.set_title(title,fontsize=9)
            ax.set_yticklabels([r['method'] for r in records] if ax is axes[0] else ['']*len(records),fontsize=7)
            ax.grid(axis='x',alpha=.2)
        figure.suptitle(dataset+': original first fold; 5 cold processes / 5 warm queries; ranges, not population CI',fontsize=10)
        figure.tight_layout()
        for ext in ['pdf','svg']:
            name='efficiency-'+dataset+'.'+ext;figure.savefig(output/name,bbox_inches='tight');paths.append(name)
        plt.close(figure)
        figure,axes=plt.subplots(1,3,figsize=(14,6),gridspec_kw={'width_ratios':[1,1,1.1]})
        point_labels=[]
        for ax,field,title in zip(axes[:2],['cold_full_pipeline_seconds_median','warm_query_seconds_median'],
                                 ['Cold full pipeline (s)','Resident fresh query (s)']):
            for i,r in enumerate(records):
                if not r['complete']:continue
                color='#227744' if r['method']=='shared_count4' else '#cc7722' if '|' in r['method'] else '#2277aa'
                ax.scatter(r[field],r['cold_same_query_RMSE_median'],color=color,s=25)
            point_labels.append([(str(i+1),r[field],r['cold_same_query_RMSE_median']) for i,r in enumerate(records) if r['complete']])
            ax.set_xscale('log');ax.set_xlabel(title);ax.set_ylabel('Same first-query RNA RMSE');ax.grid(alpha=.2)
        axes[2].axis('off')
        axes[2].text(0,1,'\n'.join(str(i+1)+'. '+r['method']+(' [censored]' if not r['complete'] else '')
                                  for i,r in enumerate(records)),va='top',fontsize=8)
        figure.suptitle(dataset+': one fixed query; native training-selected view; not full-benchmark accuracy',fontsize=10)
        figure.tight_layout()
        from .plot_labels import annotate_points
        for ax,points in zip(axes[:2],point_labels):annotate_points(ax,points)
        for ext in ['pdf','svg']:
            name='same-query-accuracy-cost-'+dataset+'.'+ext;figure.savefig(output/name,bbox_inches='tight');paths.append(name)
        plt.close(figure)
    return paths
