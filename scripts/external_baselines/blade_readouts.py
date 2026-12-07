"""Slurm-only, zero-refit original-panel readout of preserved BLADE results."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','input-status','parent','parent-status','audit','audit-status','storage-root']:p.add_argument('--'+name,type=Path,required=True)
    for name in ['input-source','input-manifest-sha256','parent-source','parent-manifest-sha256','audit-source','audit-manifest-sha256','expected-source','run-id']:p.add_argument('--'+name,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT')!=a.expected_source:p.error('Real BLADE scoring requires Slurm and exact source')
    import numpy as np
    from emfm.evaluation.external_baselines.io import validated_bundle,validated_method_run
    from emfm.evaluation.external_baselines.readouts import conditional_to_full_rna
    from emfm.evaluation.external_baselines.study import calibrated_prediction,summarize
    from emfm.models.deconvolution_baselines import fraction_mse
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.data.download import sha256_file
    index,_=validated_bundle(a.input,a.input_status,a.input_source,a.input_manifest_sha256)
    parent=validated_method_run(a.parent,a.parent_status,a.parent_source,a.parent_manifest_sha256)
    audit=validated_method_run(a.audit,a.audit_status,a.audit_source,a.audit_manifest_sha256)
    if parent['method']!='blade' or parent['input_manifest_sha256']!=a.input_manifest_sha256 or audit['input_manifest_sha256']!=a.input_manifest_sha256:
        raise ValueError('Exact common original input bundle and BLADE parent required')
    source_rows={(r['dataset'],r['fold']):r for r in json.loads((a.audit/'source-mass-audit.json').read_text())}
    parent_rows={(r['dataset'],r['fold']):r for r in json.loads((a.parent/'folds.json').read_text())}
    output,storage=persistent_task_output(Path.cwd(),a.storage_root,'external-baseline-runs',a.run_id,estimated_output_bytes=32*2**20,scratch_bytes=128*2**20)
    method='blade-source-panel-rna';rows=[]
    for item in index:
        key=(item['dataset'],item['fold']);prior=parent_rows[key];record={**prior,'method':method,'parent_qualified':prior['qualified']}
        if prior['qualified']:
            folder=a.input/item['directory'];nc=item['calibration_rows']
            with np.load(folder/'input.npz',allow_pickle=False) as z:labels=z['calibration_labels']
            with np.load(folder/'evaluation.npz',allow_pickle=False) as z:truth,groups=z['truth'],z['groups']
            with np.load(a.parent/(item['directory']+'-predictions.npz'),allow_pickle=False) as z:conditional=z['raw'];np.testing.assert_array_equal(z['truth'],truth)
            detail=json.loads((a.parent/(item['directory']+'-author.json')).read_text())
            retained=source_rows[key]
            if retained['components']!=item['components'] or retained['retained_genes']!=detail['selected_genes']:raise ValueError('Exact audited BLADE type/gene policy required')
            raw=conditional_to_full_rna(conditional,retained['source_mean_CPM_retained_fraction'])
            cal_groups=[json.dumps(row.tolist(),separators=(',',':')) for row in labels]
            prediction,gain=calibrated_prediction(item['dataset'],raw,labels,cal_groups)
            record.update(MSE=fraction_mse(prediction,truth,groups),legacy_conditional_MSE=prior['MSE'],
                          native_uncalibrated_MSE=fraction_mse(raw[nc:],truth,groups))
            np.savez_compressed(output/(item['directory']+'-predictions.npz'),raw=raw,prediction=prediction,
                                legacy_conditional=conditional,native_alpha=np.asarray(detail['native_cell_coefficients']),truth=truth,
                                ids=np.asarray(item['query_ids'][nc:]))
            (output/(item['directory']+'-calibration.json')).write_text(json.dumps(gain,default=lambda x:x.tolist() if hasattr(x,'tolist') else x,indent=2))
        rows.append(record)
        (output/'folds.json').write_text(json.dumps(rows,indent=2))
    summary={'method':method,'metrics':summarize(rows,{'kang':16,'baron':4,'cellbench':8,'gse220605':6},method),
             'zero_refit':True,'parent_qualification_preserved':True,
             'readout_assumption':'Type-specific fraction of full-panel RNA retained by BLADE source-only gene selection transfers from source mean CPM to queries; not a universal biological identity',
             'no_new_benchmark':True}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    record={'source_commit':a.expected_source,'job_id':os.environ['SLURM_JOB_ID'],'complete':True,'method':method,'storage':storage,
            'input_manifest_sha256':a.input_manifest_sha256,'parent_manifest_sha256':a.parent_manifest_sha256,'audit_manifest_sha256':a.audit_manifest_sha256}
    (output/'config.json').write_text(json.dumps(record,indent=2))
    (output/'completed.json').write_text(json.dumps({**record,'artifacts':{q.name:{'size':q.stat().st_size,'sha256':sha256_file(q)} for q in output.iterdir() if q.is_file()}},indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
