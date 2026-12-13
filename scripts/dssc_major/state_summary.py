"""Add DSSC to the original complete state experiment, preserving both signs."""
import argparse
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','baseline-summary','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--baseline-sha256',required=True)
    p.add_argument('--controlled-root',type=Path)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real complete state statistics require immutable Slurm execution')
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.dssc_major.analysis import state_summary
    from run import digest,write,seal,validate
    original=json.loads((a.baseline_summary/'completed.json').read_text())
    validated_method_run(a.baseline_summary,Path('logs/job-'+original['job_id']+'-status.json'),
                         original['source_commit'],a.baseline_sha256)
    baseline_plan=json.loads((Path(__file__).resolve().parents[2]/'configs/deconvolution-state-mixture-strong-blend-v1.json').read_text())
    rows=[];parents=[]
    for donor in baseline_plan['donors']:
        spec=original['new_parents'][donor];folder=Path(spec['directory'])
        validated_method_run(folder,Path(spec['status']),spec['source'],spec['manifest_sha256'])
        old=json.loads((folder/'query-results.json').read_text())
        newfolder=a.root/donor;m=validate(newfolder)
        if m['donor']!=donor or m['original_queries_replayed']!=25:raise ValueError('Exact original donor query set required')
        added=json.loads((newfolder/'query-results.json').read_text());lookup={(r['strength'],r['noise_seed']):r for r in old if r['method']=='shared_count4'}
        for r in added:
            q=lookup[r['strength'],r['noise_seed']]
            if any(r[k]!=q[k] for k in ['counts_sha256','truth','actual_type_counts']):raise ValueError('Original query identities changed')
        rows.extend(old);rows.extend(added)
        parents.append({'donor':donor,'job_id':m['job_id'],'manifest_sha256':digest(newfolder/'completed.json')})
        if a.controlled_root:
            controlled=a.controlled_root/donor;cm=validate(controlled)
            if cm['donor']!=donor or cm['real_query_counts_used_for_tuning']!=0:
                raise ValueError('Source-only fixed-tuning query control required')
            cr=json.loads((controlled/'query-results.json').read_text())
            for r in cr:
                q=lookup[r['strength'],r['noise_seed']]
                if any(r[k]!=q[k] for k in ['counts_sha256','truth','actual_type_counts']):raise ValueError('Controlled original query identities changed')
            rows.extend(cr);parents.append({'donor':donor,'controlled_job':cm['job_id'],'manifest_sha256':digest(controlled/'completed.json')})
    methods=[*baseline_plan['methods'],'DSSC-paper-pcc','DSSC-code-pcc','DSSC-paper-rmse']
    if a.controlled_root:
        methods.extend('DSSC-controlled-'+mode+'-init'+str(seed) for mode in ['cohort','single'] for seed in [0,1,2])
    curves,areas,donors=state_summary(rows,baseline_plan['donors'],methods)
    a.output.mkdir(parents=True,exist_ok=False)
    write(a.output/'curves.json',curves);write(a.output/'full-range-areas.json',areas)
    write(a.output/'donor-curves.json',donors)
    # Replay old 8 methods against the independently adopted full-range summary.
    previous=json.loads((a.baseline_summary/'full-range-areas.json').read_text())
    for old in previous:
        new=next(r for r in areas if r['method']==old['method'])
        for key,name in [('MSE_area','integrated_MSE'),('excess_MSE_area','integrated_excess_MSE_over_own_zero'),('L1_drift_area','integrated_L1_prediction_drift')]:
            if abs(new[key]-old[name])>1e-12:raise ValueError('Original state summary replay failed')
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'baseline_summary_sha256':a.baseline_sha256,'parents':parents,'independent_donors':8,'queries':200,
        'DSSC_uses_actual_unlabelled_25_query_cohort':True,'all_original_8_method_curves_replayed':True,
        'noise_draws_are_independent_donors':False,'paper_updated':False})


if __name__=='__main__':main()
