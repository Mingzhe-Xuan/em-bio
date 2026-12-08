"""Preserve all original queries and separate changed targets from inference."""
import gzip,json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.evaluation.donor_bootstrap.fitting import ERRORS,prediction_record
from emfm.evaluation.donor_bootstrap.study import replay
from emfm.evaluation.paired_analysis.study import write_json
from emfm.evaluation.program_screen.evaluate import serializable
from emfm.evaluation.reference_robustness.study import aggregate
from .perturb import LEVELS,measurement_case


def run(cases,genes,query_counts,bootstrap,dataset,output,fit,seeds,scenario):
    began=perf_counter();output=Path(output);donors=bootstrap['datasets'][dataset]['donors']
    methods=['shared_count4','raw_free','emixed-rna'];rows=[];audits=[];cache={};unique=0
    with gzip.open(output/'fit-traces.jsonl.gz','xt',encoding='utf-8') as trace:
        def original_fit(context,multiplicity):return fit(context,donors,multiplicity)
        original,anchor=replay(cases,bootstrap['datasets'][dataset],bootstrap,original_fit,trace)
        for method,value in bootstrap['replay_RMSE'][dataset].items():
            if anchor['RMSE'][method] is None or abs(anchor['RMSE'][method]-value)>bootstrap['replay_tolerance']:
                anchor['complete']=False
        write_json(output/'all-ones-replay.json',anchor)
        if not anchor['complete']:raise ValueError('Full original estimator replay required')
        for level in LEVELS[scenario]:
            for seed in seeds:
                for case in cases:
                    context=case['inference'];key=context.case_id
                    new,truth,audit=measurement_case(context,genes[key],query_counts[key],scenario,level,seed)
                    signature=(key,audit['retained_gene_positions_sha256'],new.observed.tobytes())
                    reused=signature in cache or level==1
                    if signature in cache:record=cache[signature]
                    elif level==1:record=original[key];cache[signature]=record
                    else:
                        unique+=1
                        try:
                            if truth is None:raise ValueError('Zero-depth query; no redraw')
                            record=fit(new,donors,{d:1 for d in donors})
                            record['fixed_original_panel']=scenario=='query_depth'
                        except ERRORS as exc:
                            fail={'prediction':None,'qualified':False,'status':'measurement_support_or_fit_exception',
                                  'error':type(exc).__name__+': '+str(exc)}
                            record={'methods':{m:dict(fail) for m in bootstrap['methods']},'raw_initialization':{'converged':False}}
                        cache[signature]=record
                        trace.write(json.dumps({'case_id':key,'scenario':scenario,'level':level,'seed':seed,'fit':record},
                            default=serializable,allow_nan=False)+'\n');trace.flush()
                    values={**record['methods'],'raw_free':prediction_record(record['raw_initialization'],len(context.types))}
                    audits.append({'case_id':key,**audit,'fit_reused_for_identical_inference_input':reused})
                    for method,value in values.items():
                        valid=value['qualified'] and truth is not None
                        mse=float(np.mean((np.asarray(value['prediction'])-truth)**2)) if valid else None
                        rows.append({'scenario':scenario,'level':level,'seed':seed,'case_id':key,'donor':context.query_donor,
                            'condition':context.condition,'method':method,**value,'qualified':valid,'MSE':mse,
                            'truth':None if truth is None else truth.tolist(),'target':audit['target']})
                write_json(output/'progress.json',{'scenario':scenario,'level':level,'seed':seed,'method_rows':len(rows),'new_perturbed_query_refits':unique})
    points=[r for level in LEVELS[scenario] for r in aggregate(rows,cases,seeds,scenario,level,methods)]
    for name,value in [('query-method-results.json',rows),('measurement-audits.json',audits),('curve-points.json',points)]:
        write_json(output/name,value)
    summary={'dataset':dataset,'scenario':scenario,'levels':LEVELS[scenario],'seeds':seeds,'methods':methods,'points':points,
        'method_rows':len(rows),'original_query_refits':len(original),'new_perturbed_query_refits':unique,
        'actual_retained_query_RNA_truth_recomputed':True,'truth_supplied_to_inference':False,
        'main_panels_and_main_table_unchanged':True,'no_new_benchmark':True,
        'no_cell_composition_or_full_panel_reconstruction_claim':True,'seconds':perf_counter()-began}
    write_json(output/'summary.json',summary);return summary


def plots(points,output,dataset,scenario):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.5),constrained_layout=True)
    fig.suptitle(dataset.title()+': '+scenario.replace('_',' '))
    for method in ['shared_count4','raw_free','emixed-rna']:
        data=sorted([r for r in points if r['method']==method],key=lambda r:r['level'])
        axes[0].plot([r['level'] for r in data],[r['RMSE'] if r['complete'] else np.nan for r in data],marker='o',label=method)
        axes[1].plot([r['level'] for r in data],[r['qualified_query_seed_rows']/r['expected_query_seed_rows'] for r in data],marker='o',label=method)
    axes[0].set_ylabel('Retained-query panel RNA RMSE');axes[1].set_ylabel('Qualified query-seed fraction')
    for ax in axes:
        ax.set_xlabel('Query molecule retention' if scenario=='query_depth' else 'Gene retention fraction')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);axes[1].set_ylim(-.02,1.02)
    for extension in ['pdf','svg']:fig.savefig(Path(output)/('measurement-robustness.'+extension),bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
