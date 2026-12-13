"""Original-fold and measured-state fixed-signature controls; no new benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','prepared','control-root','native-state-root','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Actual fixed-signature fits and evaluation require immutable Slurm execution')
    import numpy as np
    from scipy import sparse
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.external_baselines.study import calibrated_prediction
    from emfm.evaluation.dssc_baseline.adapter import source_profile
    from emfm.evaluation.dssc_major.fixed_signature import fixed_signature_nnls
    from emfm.evaluation.dssc_major.workflow import original_state_rows
    from emfm.evaluation.dssc_major.analysis import state_summary
    from emfm.models.deconvolution_baselines import fraction_mse
    from run import digest,write,seal,validate
    code=Path(__file__).resolve().parents[2];plan=json.loads((code/'configs/dssc-major-v1.json').read_text())
    base=json.loads((code/plan['base_protocol']).read_text());spec=base['input']
    index,_=validated_bundle(a.input,Path('logs/job-'+spec['job_id']+'-status.json'),spec['source'],spec['manifest_sha256'])
    validate(a.prepared);a.output.mkdir(parents=True,exist_ok=False);main=[];state=[];proofs=[]
    for item in index:
        folder=a.input/item['directory']
        with np.load(folder/'input.npz',allow_pickle=False) as z:y,types,labels=z['queries'],z['source_types'],z['calibration_labels']
        source=sparse.load_npz(folder/'source-counts.npz');phi=source_profile(source,types,len(item['components']))
        with np.load(folder/'evaluation.npz',allow_pickle=False) as z:truth,groups=z['truth'],z['groups']
        with np.load(a.prepared/item['directory']/'panel.npz',allow_pickle=False) as z:
            positions,retained,signature=z['positions'],z['retained'],z['reference']
        models={'fixed-NNLS-full':(y,phi,None),'fixed-NNLS-marker':(y[:,positions],signature,retained)}
        for name,(values,reference,mass) in models.items():
            row={'dataset':item['dataset'],'fold':item['fold'],'method':name,'complete':False}
            try:
                q=fixed_signature_nnls(values,reference,mass)
                prediction,_=calibrated_prediction(item['dataset'],q,labels,[json.dumps(v.tolist()) for v in labels])
                row.update(complete=True,MSE=fraction_mse(prediction,truth,groups))
                np.savez_compressed(a.output/(item['directory']+'-'+name+'.npz'),prediction=prediction,truth=truth,groups=groups)
            except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:row.update(MSE=None,error=str(exc))
            main.append(row)
        if item['dataset']=='kang' and item['original_case_audit']['condition']=='ctrl':
            donor=item['original_case_audit']['donor'];control=a.control_root/donor;m=validate(control)
            origin=json.loads((control/'config.json').read_text());parent=a.native_state_root/('appendix-state-mixture-'+donor+'-v2')
            original=json.loads((parent/'completed.json').read_text())
            validated_method_run(parent,Path('logs/job-'+original['job_id']+'-status.json'),original['source_commit'],origin['parent_manifest_sha256'])
            generation=json.loads((parent/'generation.json').read_text())
            with np.load(parent/'query-counts.npz',allow_pickle=False) as z:
                queries=z['counts'];original_state_rows(generation,queries,z['generator_qualified'])
            with np.load(control/'source-tuning-panel/panel.npz',allow_pickle=False) as z:
                pos,mass,reference=z['positions'],z['retained'],z['reference']
            for name,(values,ref,keep) in {'fixed-NNLS-full':(queries,phi,None),'fixed-NNLS-marker':(queries[:,pos],reference,mass)}.items():
                predictions=fixed_signature_nnls(values,ref,keep)
                for old,q in zip(generation,predictions):
                    state.append({**{k:old[k] for k in ['strength','noise_seed','counts_sha256','truth','actual_type_counts']},
                        'donor':donor,'method':name,'prediction':q.tolist(),
                        'MSE':float(np.mean((q-np.asarray(old['truth']))**2)),
                        'native_budget_output_valid':True,'stationarity_qualified':True})
            proofs.append({'donor':donor,'control_job':m['job_id'],'control_manifest_sha256':digest(control/'completed.json'),
                           'state_parent_sha256':origin['parent_manifest_sha256']})
    metrics=[]
    for dataset,n in plan['datasets'].items():
        for method in ['fixed-NNLS-full','fixed-NNLS-marker']:
            own=[r for r in main if r['dataset']==dataset and r['method']==method]
            if len(own)!=n:raise ValueError('Complete original main denominator required')
            valid=all(r['complete'] for r in own)
            metrics.append({'dataset':dataset,'method':method,'expected_folds':n,'complete_folds':sum(r['complete'] for r in own),
                            'RMSE':float(np.sqrt(np.mean([r['MSE'] for r in own]))) if valid else None})
    donors=list(json.loads((code/'configs/deconvolution-state-mixture-v1.json').read_text())['donors'])
    curves,areas,donor_rows=state_summary(state,donors,['fixed-NNLS-full','fixed-NNLS-marker'])
    write(a.output/'main-metrics.json',metrics);write(a.output/'main-folds.json',main)
    write(a.output/'state-curves.json',curves);write(a.output/'state-areas.json',areas);write(a.output/'state-donor-curves.json',donor_rows)
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'input_manifest_sha256':spec['manifest_sha256'],'prepared_manifest_sha256':digest(a.prepared/'completed.json'),
        'control_parents':proofs,'paper_updated':False,'new_benchmark':False,
        'role':'Explanatory fixed-signature ablation; no adaptive C or graph penalties, deterministic NNLS',
        'panel_policy':'Original main DSSC panel; state control uses the exact source-only tuned marker panel',
        'readout':'Reconstructed selected RNA, divided by source retained mass, original calibration'})


if __name__=='__main__':main()
