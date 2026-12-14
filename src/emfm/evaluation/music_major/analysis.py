"""Average stochastic losses before paired biological-unit sensitivity analysis."""
import numpy as np
from emfm.evaluation.paired_analysis.stats import sample_errors,pair_summary


def paired_seed_losses(canonical,primary,predictions,*,seed=20261208,repeats=2000):
    if not predictions or any(set(p)!=set(canonical) for p in predictions):
        raise ValueError('Every seed must retain every original fold, including failures')
    rows=[]
    for dataset in ['kang','baron','cellbench','gse220605']:
        keys=sorted(k for k in canonical if k[0]==dataset)
        failed=[k[1] for k in keys if not primary[k]['qualified'] or any(p[k] is None for p in predictions)]
        if failed:
            rows.append({'dataset':dataset,'complete':False,'failed_folds':failed,'seed_count':len(predictions)});continue
        ea=[];eb=[];w=[];clusters=[]
        for key in keys:
            f=canonical[key];ea.extend(sample_errors(primary[key]['prediction'],f['truth']))
            eb.extend(np.mean([sample_errors(p[key],f['truth']) for p in predictions],axis=0))
            w.extend(f['weights']);clusters.extend(f['clusters'])
        rows.append({'dataset':dataset,'complete':True,'seed_count':len(predictions),
            'stochastic_losses_averaged_not_predictions':True,
            **pair_summary(ea,eb,w,clusters,repeats=repeats,seed=seed)})
    return rows
