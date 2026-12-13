"""Aggregate every declared native attempt, including full failure denominators."""
import argparse,json,os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['roster','baseline-state','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--roster-sha256',required=True);p.add_argument('--baseline-sha256',required=True)
    p.add_argument('--recover-native-export',action='store_true')
    p.add_argument('--only-mode',choices=['native-cohort','reference-auxiliary'])
    for name in ['rscript','r-library','storage-root']:p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):p.error('Real metric replay requires Slurm snapshot')
    if a.recover_native_export and any(getattr(a,n) is None for n in ['rscript','r_library','storage_root']):
        p.error('Declared native export recovery requires R and task paths')
    import numpy as np
    from emfm.evaluation.music2_baseline.study import digest,write,seal,validate_parent
    from emfm.evaluation.dssc_major.analysis import state_summary
    if digest(a.roster)!=a.roster_sha256:raise ValueError('Exact declared run roster required')
    plan=json.loads((Path(__file__).resolve().parents[2]/'configs/music2-baseline-v1.json').read_text())
    if a.only_mode:plan={**plan,'state_modes':[a.only_mode]}
    protocol=json.loads((Path(__file__).resolve().parents[2]/'configs/deconvolution-state-mixture-v1.json').read_text())
    roster=json.loads(a.roster.read_text());attempts=[];main=[];state=[];parents=[]
    a.output.mkdir(parents=True,exist_ok=False)
    for item in roster:
        folder=Path(item['output']);meta=json.loads((folder/'completed.json').read_text())
        validate_parent(folder,digest(folder/'completed.json'))
        if meta['source_commit']!=item['source_commit'] or meta['job_id']!=item['job_id']:
            raise ValueError('Exact submitted source/identity required')
        parents.append({'job_id':meta['job_id'],'source_commit':meta['source_commit'],'manifest_sha256':digest(folder/'completed.json')})
        if item['kind']=='main':main.append(json.loads((folder/'summary.json').read_text()));continue
        if meta['mode'] not in plan['state_modes']:raise ValueError('Roster must match the explicitly declared analysis scope')
        rows=json.loads((folder/'query-results.json').read_text())
        failure=json.loads((folder/'failure.json').read_text()) if (folder/'failure.json').exists() else None
        recovered=False
        if failure and a.recover_native_export:
            from emfm.evaluation.music2_baseline.recovery import known_export_failure,recover_state
            if known_export_failure(failure['error']):
                destination=a.output/'recovered-native'/meta['donor']/meta['mode']/str(meta['seed'])
                rows,detail=recover_state(folder,meta,destination,rscript=a.rscript,r_library=a.r_library,storage_root=a.storage_root)
                recovered=True
        if not recovered:
            detail=json.loads((folder/'fit-summary.json').read_text())['detail'] if not failure else None
        if len(rows)!=25:raise ValueError('All original state query rows required')
        state.extend(rows);attempts.append({'donor':meta['donor'],'mode':meta['mode'],'seed':meta['seed'],
            'valid_queries':sum(r['native_budget_output_valid'] for r in rows),
            'native_convergence_queries':sum(r['stationarity_qualified'] for r in rows),
            'failure':failure,'export_recovered_without_refit':recovered,'native_detail':detail})
    write(a.output/'query-results.json',state)
    curves=[];areas=[];donor_curves=[]
    for mode in plan['state_modes']:
        for seed in plan['final_seeds']:
            chosen=[r.copy() for r in state if r['method']=='MuSiC2-'+mode and r['seed']==seed]
            if len(chosen)!=200 or {r['donor'] for r in chosen}!=set(protocol['donors']):raise ValueError('All eight original donors required')
            if not all(r['native_budget_output_valid'] for r in chosen):
                areas.append({'mode':mode,'seed':seed,'method':'MuSiC2-'+mode,'queries':200,
                    'valid_queries':sum(r['native_budget_output_valid'] for r in chosen),'MSE_area':None,
                    'excess_MSE_area':None,'L1_drift_area':None,'native_convergence_queries':sum(r['stationarity_qualified'] for r in chosen)})
                continue
            cc,aa,dd=state_summary(chosen,protocol['donors'],['MuSiC2-'+mode])
            for r in cc:r.update(mode=mode,seed=seed)
            for r in dd:r.update(mode=mode,seed=seed)
            for r in aa:r.update(mode=mode,seed=seed,valid_queries=200,native_convergence_queries=r.pop('stationary_queries'))
            curves.extend(cc);areas.extend(aa);donor_curves.extend(dd)
    repeated=[]
    for mode in plan['state_modes']:
        own=[r for r in areas if r['mode']==mode];complete=all(r['MSE_area'] is not None for r in own)
        header={'mode':mode,'repeats':len(own),'complete_repeats':sum(r['MSE_area'] is not None for r in own),
                'native_convergence_queries':[r['native_convergence_queries'] for r in own]}
        for metric in ['MSE_area','excess_MSE_area','L1_drift_area']:
            values=[r[metric] for r in own]
            header[metric+'_mean']=float(np.mean(values)) if complete else None
            header[metric+'_sd']=float(np.std(values,ddof=1)) if complete else None
        repeated.append(header)
    validate_parent(a.baseline_state,a.baseline_sha256)
    write(a.output/'main-summary.json',main);write(a.output/'state-attempts.json',attempts)
    write(a.output/'curves.json',curves);write(a.output/'state-areas.json',areas)
    write(a.output/'donor-curves.json',donor_curves);write(a.output/'repeated-summary.json',repeated)
    write(a.output/'original-state-areas.json',json.loads((a.baseline_state/'full-range-areas.json').read_text()))
    seal(a.output,{'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
        'parents':parents,'roster_sha256':a.roster_sha256,'baseline_manifest_sha256':a.baseline_sha256,
        'independent_state_donors':8,'repeats_are_algorithm_randomness':True,'all_failures_retained':True,
        'native_export_recovery_enabled':a.recover_native_export,
        'analysed_state_modes':plan['state_modes'],
        'exports_recovered_without_refit':sum(r['export_recovered_without_refit'] for r in attempts)})

if __name__=='__main__':main()
