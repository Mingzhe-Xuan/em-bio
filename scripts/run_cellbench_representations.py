"""Compare frozen native embeddings using the fixed CellBench labels and splits."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('configs/cellbench-counts-pilot-v1.json'))
    parser.add_argument('--representation-cache',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real representation evaluation requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.','..'):
        parser.error('Basename run ID required')
    import numpy as np
    from emfm.data.cellbench import COMPONENTS
    from emfm.data.cellbench_task import load_cellbench_cache,split_cellbench_records
    from emfm.data.cellbench_embedding import load_representation_cache
    from emfm.data.download import sha256_file
    from emfm.models.count_mixture import rna_fractions_from_read_weights
    from emfm.models.deconvolution_baselines import (
        fit_ridge_path,predict_ridge,fraction_mse,reference_embedding_weights,source_yield_calibration)

    started = perf_counter();plan = json.loads(args.protocol.read_text())
    data,_,source_done = load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
    ids = [tech+':'+r['cell_id'] for tech in plan['platforms'] for r in data[tech]['records']]
    arrays,_,cache_config,cache_done = load_representation_cache(args.representation_cache,sha256_file(args.protocol),ids)
    output = Path('runs/deconvolution')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    config = {'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
        'protocol_sha256':sha256_file(args.protocol),'representation_cache':str(args.representation_cache),
        'representation_config_sha256':cache_done['config_sha256'],'cache_config':cache_config,
        'shared_cache_cost':{k:cache_done[k] for k in ('encoding_seconds','total_seconds','peak_cuda_allocated_bytes')},
        'scope':plan['scope']}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    metrics = [];artifacts = {};offset = 0
    pooled = dict(zip(arrays['pooled_ids'].tolist(),arrays['pooled_embeddings']))
    for tech in plan['platforms']:
        item = data[tech];features = arrays['embeddings'][offset:offset+len(item['records'])];offset += len(features)
        for amount in plan['held_amounts_pg']:
            fold = split_cellbench_records(item['records'],item['fractions'],amount,plan['split'])
            if not fold['eligible']:
                raise ValueError('All frozen folds must remain eligible')
            fold_id = tech+'_heldpg_'+str(amount).replace('.','p');folder = output/fold_id;folder.mkdir()
            roles = fold['roles'];nominal = fold['nominal_fractions'];query = roles['evaluation'];cal = roles['final_calibration']
            predictions = {};costs = {};traces = {};gains = {}
            refs = roles['reference'];ref_started = perf_counter()
            reference_vectors = {
                'mean_encoded_reference':np.asarray([features[refs[fold['pure_components'][refs] == k]].mean(axis=0) for k in range(3)]),
                'encoded_pooled_reference':np.asarray([pooled[fold_id+':'+k] for k in COMPONENTS])}
            reference_seconds = perf_counter()-ref_started
            for reference_key,reference in reference_vectors.items():
                for solver in ('nnls','simplex_lsq'):
                    name = reference_key+'_'+solver;one_started = perf_counter()
                    raw,trace = reference_embedding_weights(features[np.concatenate([cal,query])],reference,solver)
                    gain = source_yield_calibration(raw[:len(cal)],nominal[cal],plan['source_yield_calibration']['minimum_share_floor'])
                    predictions[name+'_raw'] = raw[len(cal):]
                    predictions[name+'_calibrated'] = rna_fractions_from_read_weights(raw[len(cal):],gain['relative_source_yields'])
                    elapsed = perf_counter()-one_started+reference_seconds
                    costs[name+'_raw'] = elapsed;costs[name+'_calibrated'] = elapsed;traces[name] = trace;gains[name] = gain
            one_started = perf_counter();inner = np.concatenate([refs,roles['inner_calibration']]);validation = roles['validation']
            candidates = fit_ridge_path(features[inner],nominal[inner],plan['supervised_readout']['ridge_alphas'])
            choices = [{'alpha':m['alpha'],'validation_macro_mse':fraction_mse(
                predict_ridge(features[validation],m),nominal[validation],fold['mix_ids'][validation])} for m in candidates]
            selected = min(choices,key=lambda r:r['validation_macro_mse'])
            final = np.concatenate([refs,cal]);model = fit_ridge_path(features[final],nominal[final],[selected['alpha']])[0]
            predictions['supervised_native_embedding_ridge'] = predict_ridge(features[query],model)
            costs['supervised_native_embedding_ridge'] = perf_counter()-one_started
            np.savez_compressed(folder/'ridge_model.npz',**model)
            (folder/'ridge_selection.json').write_text(json.dumps({'choices':choices,'selected':selected},indent=2))
            split = {'roles':{k:[item['records'][i]['cell_id'] for i in rows] for k,rows in roles.items()}}
            (folder/'split.json').write_text(json.dumps(split,indent=2))
            (folder/'diagnostics.json').write_text(json.dumps({'fits':traces,'calibration':gains},
                default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)))
            np.savez_compressed(folder/'predictions.npz',**predictions,nominal_fractions=nominal[query],
                cell_ids=np.asarray([item['records'][i]['cell_id'] for i in query]),composition_groups=fold['mix_ids'][query])
            for name,predicted in predictions.items():
                mse = fraction_mse(predicted,nominal[query],fold['mix_ids'][query])
                base = name.rsplit('_',1)[0]
                metrics.append({'fold':fold_id,'platform':tech,'held_amount_pg':amount,'model':name,
                    'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),
                    'task_seconds_including_calibration':costs[name],
                    'converged_calibration_and_query':all(r['converged'] for r in traces[base]['fits']) if base in traces else None,
                    'scope':plan['scope']})
            for path in folder.iterdir():
                artifacts[path.relative_to(output).as_posix()] = {'size':path.stat().st_size,'sha256':sha256_file(path)}
    with (output/'metrics.jsonl').open('w') as handle:
        for row in metrics:handle.write(json.dumps(row)+'\n')
    artifacts['metrics.jsonl'] = {'size':(output/'metrics.jsonl').stat().st_size,'sha256':sha256_file(output/'metrics.jsonl')}
    done = {'schema_version':1,'commit':commit,'job_id':os.environ['SLURM_JOB_ID'],
        'config_sha256':sha256_file(output/'config.json'),'artifacts':artifacts,'eligible_folds':len({r['fold'] for r in metrics}),
        'seconds':perf_counter()-started,'scope':plan['scope']}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__ == '__main__':main()
