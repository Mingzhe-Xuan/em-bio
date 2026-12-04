"""Evaluate exact nominal-label rounding bounds for completed frozen predictions."""
import argparse
import json
import os
from pathlib import Path
import time


def verified_predictions(directory):
    import numpy as np
    from emfm.data.download import sha256_file
    directory=Path(directory);c=json.loads((directory/'config.json').read_text());d=json.loads((directory/'completed.json').read_text())
    s=json.loads(Path('logs/job-'+d['job_id']+'-status.json').read_text())
    if s['exit_code']!=0 or s['source_commit']!=d['commit'] or c['commit']!=d['commit'] or sha256_file(directory/'config.json')!=d['config_sha256']:
        raise ValueError('Independent successful prediction provenance required')
    result={}
    for relative,r in d['artifacts'].items():
        if not relative.endswith('/predictions.npz'):continue
        path=directory/relative
        if path.stat().st_size!=r['size'] or sha256_file(path)!=r['sha256']:raise ValueError('Full prediction integrity required')
        with np.load(path,allow_pickle=False) as z:result[path.parent.name]={k:z[k] for k in z.files}
    if len(result)!=8:raise ValueError('All original eight folds required')
    return result,d['config_sha256']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real prediction audit requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Basename run ID required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.evaluation.rounding import shared_rounding_mse_bounds
    started=time.perf_counter();sources={};hashes={};results=[]
    for support in ('all','se600','se100'):
        name='cellbench_squarem_only_'+support+'_20261204_v1';sources[name],hashes[name]=verified_predictions('runs/deconvolution/'+name)
    for size in ('600','100'):
        for suffix in ('readout','fixedparts'):
            name='cellbench_state_se'+size+'m_'+suffix+'_20261204_v1'
            sources[name],hashes[name]=verified_predictions('runs/deconvolution/'+name)
    for support in ('all','se600','se100'):
        a_name='cellbench_squarem_only_'+support+'_20261204_v1';a_data=sources[a_name]
        for size in ('600','100'):
            for suffix in ('readout','fixedparts'):
                b_name='cellbench_state_se'+size+'m_'+suffix+'_20261204_v1';b_data=sources[b_name]
                keys=['supervised_native_embedding_ridge'] if suffix=='readout' else [
                    'native_validation_selected_readout','native_cell_validation_selected_readout',
                    'native_full_validation_selected_readout','native_dataset_validation_selected_readout']
                for key in keys:
                    left=[];right=[];truth=[];groups=[];weights=[]
                    if set(a_data)!=set(b_data):raise ValueError('Exact fold set required')
                    for fold in sorted(a_data):
                        a=a_data[fold];b=b_data[fold]
                        for axis in ('cell_ids','composition_groups','nominal_fractions'):
                            np.testing.assert_array_equal(a[axis],b[axis])
                        g=a['composition_groups'];unique=np.unique(g)
                        if unique.tolist()!=['6','7','8']:raise ValueError('Exact physical three-composition query required')
                        weights.extend([1/(8*3*np.sum(g==v)) for v in g])
                        left.extend(a['multinomial_squarem_calibrated']);right.extend(b[key]);truth.extend(a['nominal_fractions']);groups.extend(g)
                    bounds=shared_rounding_mse_bounds(left,right,truth,groups,weights,.005)
                    results.append({'first_run':a_name,'second_run':b_name,'second_model':key,**bounds})
    output=Path('runs/deconvolution-audit')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'source_config_sha256':hashes,'delta':.005,'truth_shared_across_platforms_and_amounts':True,
            'scope':'Evaluation-only nominal rounding, with fixed predictions/calibration; no biological confidence interval'}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    with (output/'metrics.jsonl').open('w') as f:
        for r in results:f.write(json.dumps(r)+'\n')
    done={**config,'config_sha256':sha256_file(output/'config.json'),'comparisons':len(results),'seconds':time.perf_counter()-started,
          'artifacts':{'metrics.jsonl':{'size':(output/'metrics.jsonl').stat().st_size,'sha256':sha256_file(output/'metrics.jsonl')}}}
    (output/'completed.json').write_text(json.dumps(done,indent=2));print(json.dumps(done),flush=True)


if __name__=='__main__':main()
