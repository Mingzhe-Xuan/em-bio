"""Original RNA-mixture task roles for author-core statistical comparisons."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse


def original_mixture_tasks(dataset):
    tasks=[]
    if dataset=='cellbench':
        from .cellbench_task import load_cellbench_cache,split_cellbench_records
        path=Path('configs/cellbench-counts-pilot-v1.json');parent=json.loads(path.read_text())
        data,_,source=load_cellbench_cache(parent['cache_directory'],parent['cache_config_sha256'])
        for tech in parent['platforms']:
            item=data[tech]
            for amount in parent['held_amounts_pg']:
                f=split_cellbench_records(item['records'],item['fractions'],amount,parent['split'])
                if not f['eligible']:raise ValueError('Every original CellBench fold required')
                tasks.append({'fold':tech+'_heldpg_'+str(amount).replace('.','p'),'source':tech,'counts':item['counts'],
                    'labels':f['nominal_fractions'],'pure':f['pure_components'],'groups':f['mix_ids'],'genes':item['gene_ids'],
                    'ids':np.asarray([r['cell_id'] for r in item['records']]),'reference':f['roles']['reference'],
                    'calibration':f['roles']['final_calibration'],'evaluation':f['roles']['evaluation']})
        floor=parent['source_yield_calibration']['minimum_share_floor'];target='Nominal RNA mass fractions'
        pseudocount=parent['reference_profile']['pseudocount_per_gene']
        solver=next(s for s in parent['count_solvers'] if s['solver']=='em')
        settings={'max_iter':solver['max_iter'],'tolerance':solver['tolerance']}
    elif dataset=='gse220605':
        from .independent_task import load_independent_cache
        path=Path('configs/independent-cellmix-v1.json');parent=json.loads(path.read_text());data,folds,source=load_independent_cache(parent)
        for name,f in folds.items():
            tasks.append({'fold':name,'source':dataset,'counts':sparse.csr_matrix(data['values']),'labels':data['labels'],
                'pure':data['pure_components'],'groups':data['groups'],'genes':data['gene_ids'],'ids':data['sample_ids'],
                'reference':f['reference'],'calibration':f['training_mixture'],'evaluation':f['evaluation']})
        floor=parent['calibration']['minimum_share'];target='Nominal cell-number fractions'
        pseudocount=parent['reference_pseudocount'];settings={'max_iter':parent['count_max_iter'],'tolerance':parent['count_tolerance']}
    else:raise ValueError('Original frozen RNA mixture task required')
    expected=8 if dataset=='cellbench' else 6
    if len(tasks)!=expected:raise ValueError('All original outer folds required')
    for task in tasks:
        if set(task['evaluation'])&(set(task['reference'])|set(task['calibration'])):
            raise ValueError('Original queries must be excluded from reference and calibration')
    return tasks,parent,path,{'floor':floor,'target':target,'source':source,'pseudocount':pseudocount,'count_settings':settings}
