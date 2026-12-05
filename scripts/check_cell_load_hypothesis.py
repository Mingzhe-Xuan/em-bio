"""Reproduce fixed exact population checks of calibrated cellular RNA variation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import binom

from emfm.models.cell_pool import CellPoolSettings, DiscreteCellLoads, fit_cell_pool_em
from emfm.models.cell_pool.calibrated_starts import fit_calibrated_pair_from_moments


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/cell-pool-heterogeneity-v1.json'))
    parser.add_argument('--storage-root',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--expected-source',required=True)
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Cross-case population batches require Slurm')
    if os.environ['EMFM_JOB_SOURCE_COMMIT']!=args.expected_source:
        raise ValueError('Exact submitted scientific source required')
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    from emfm.data.download import sha256_file
    started=perf_counter();payload=args.config.read_bytes();config=json.loads(payload)
    output,storage=persistent_task_output(Path.cwd(),args.storage_root,'cell-load-population',args.run_id,
                       estimated_output_bytes=4*1024**2,scratch_bytes=64*1024**2)
    recipe={'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],
            'config_sha256':hashlib.sha256(payload).hexdigest(),'protocol':config,'storage':storage}
    (output/'config.json').write_text(json.dumps(recipe,indent=2))
    phi=np.asarray(config['reference']);distribution=DiscreteCellLoads(**config['load_distribution'])
    distribution.validate(2)
    rows=[]
    for population in config['populations']:
        omega=np.asarray(population['type_count_probabilities'])
        for depth in config['depths']:
            y=np.arange(depth+1);counts=np.c_[y,depth-y]
            u=np.asarray(distribution.relative_loads[0])[:,None]
            v=np.asarray(distribution.relative_loads[1])[None,:]
            mean=np.asarray(config['mean_relative_yields'])
            mixed=mean[0]*u/(mean[0]*u+mean[1]*v)
            support=np.r_[0.,mixed.ravel(),1.]
            rho=np.outer(distribution.probabilities[0],distribution.probabilities[1])
            probabilities=np.r_[omega[0],omega[1]*rho.ravel(),omega[2]]
            q=phi[0,1]+(phi[0,0]-phi[0,1])*support
            frequency=binom.pmf(y[:,None],depth,q[None,:])@probabilities
            truth=omega[2]+omega[1]/2
            for variant in config['variants']:
                settings=CellPoolSettings(**variant['settings'])
                calibration=distribution if settings.rna_yield_variation=='cell_specific' else None
                fit_started=perf_counter();initialization=None
                if variant.get('initialization')=='calibrated_pair_moments':
                    initialized=fit_calibrated_pair_from_moments(counts,phi,distribution,weights=frequency,
                                                                  settings=settings,**config['optimizer'],
                                                                  **config['moment_initialization'])
                    fit=initialized.selected_fit
                    initialization={'root_report':initialized.root_report,
                      'multiple_equivalent_candidates':initialized.multiple_equivalent_candidates,
                      'training_equivalent_indices':initialized.training_equivalent_indices,
                      'all_candidate_fits':[{'cell_fractions':f.cell_fractions.tolist(),
                        'relative_yields':f.relative_rna_yields.tolist(),'converged':f.converged,
                        'iterations':f.iterations,'loglikelihood':f.log_likelihood_trace[-1]} for f in initialized.fitted_candidates]}
                else:
                    fit=fit_cell_pool_em(counts,phi,2,weights=frequency,settings=settings,
                                         load_distribution=calibration,**config['optimizer'])
                rows.append({'population':population['id'],'depth':depth,'variant':variant['id'],
                             'true_A_cell_fraction':float(truth),'estimated_A_cell_fraction':None if fit is None else float(fit.cell_fractions[0]),
                             'estimated_A_mean_yield':None if fit is None else float(fit.relative_rna_yields[0]),
                             'population_KL':None if fit is None else float(frequency@np.log(frequency)-fit.log_likelihood_trace[-1]),
                             'converged':False if fit is None else fit.converged,'iterations':None if fit is None else fit.iterations,
                             'settings':settings.to_dict(),'seconds':perf_counter()-fit_started,'initialization':initialization,
                             'calibration':getattr(fit,'load_distribution',None)})
                temporary=output/'population.json.tmp'
                temporary.write_text(json.dumps({**recipe,'all_rows':rows,'pipeline_complete':False},indent=2))
                temporary.replace(output/'population.json')
                print(json.dumps(rows[-1]),flush=True)
    result={**recipe,'scope':config['scope'],'all_rows':rows,'pipeline_complete':True,
            'note':'No sampled dataset, real cell matrix, safe confidence interval, model novelty or global likelihood guarantee.'}
    (output/'population.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    complete={**recipe,'rows':len(rows),'converged_rows':sum(r['converged'] for r in rows),
              'seconds':perf_counter()-started,'artifacts':{name:{'size':(output/name).stat().st_size,
               'sha256':sha256_file(output/name)} for name in ('config.json','population.json')}}
    (output/'completed.json').write_text(json.dumps(complete,indent=2))
    print(json.dumps({'output':str(output),'rows':len(rows),'complete':True}),flush=True)


if __name__=='__main__':main()
