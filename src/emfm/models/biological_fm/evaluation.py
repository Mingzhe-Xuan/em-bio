"""Read-only scores after complete query-blind producer acceptance."""
from pathlib import Path
import numpy as np
from emfm.models.deconvolution_baselines import fraction_mse
from emfm.evaluation.external_baselines.study import summarize


def score_original_cases(original_index,encoded_index,encoded_root,original_root,model):
    original={(r['dataset'],r['fold']):r for r in original_index if r['dataset'] in ['kang','baron']}
    encoded={(r['dataset'],r['fold']):r for r in encoded_index}
    if (len(original)!=20 or len(encoded)!=20 or len(encoded_index)!=20 or set(original)!=set(encoded)
            or {d:sum(k[0]==d for k in original) for d in ['kang','baron']}!={'kang':16,'baron':4}):
        raise ValueError('Same complete original20 cases required; no successful subset')
    rows=[];methods=None
    for key,item in original.items():
        entry=encoded[key]
        if entry['directory']!=item['directory'] or not entry['checkpoint_replay_verified']:
            raise ValueError('Exact original case and replayed checkpoint required')
        with np.load(Path(encoded_root)/entry['directory']/'predictions.npz',allow_pickle=False) as z:
            if z['sample_ids'].tolist()!=item['query_ids'] or item['calibration_rows']!=0 or item['evaluation_rows']!=1:
                raise ValueError('Exact original one-query ID and zero calibration required')
            predictions={k:z[k] for k in z.files if k!='sample_ids'}
        if methods is None:methods=set(predictions)
        if set(predictions)!=methods or not methods or 'native-inner-selected' not in methods:
            raise ValueError('Every fixed native readout on every original case required')
        for value in predictions.values():
            if (value.shape!=(1,len(item['components'])) or not np.isfinite(value).all()
                    or np.any(value < -1e-8) or not np.allclose(value.sum(1),1,atol=1e-6,rtol=0)):
                raise ValueError('Complete finite original-axis simplex predictions required before truth loading')
        with np.load(Path(original_root)/item['directory']/'evaluation.npz',allow_pickle=False) as z:
            truth,groups=z['truth'],z['groups']
        for name,value in predictions.items():
            rows.append({'dataset':item['dataset'],'fold':item['fold'],'method':model+':'+name,'model':model,
                         'readout':name,'qualified':True,'MSE':fraction_mse(value,truth,groups),
                         'source_unit':item['source_unit'],'target':item['target']})
    summary=[]
    for name in sorted(methods):
        method=model+':'+name
        summary.extend(summarize([r for r in rows if r['method']==method],{'kang':16,'baron':4},method))
    return rows,summary
