"""Original full task roles for additional train-reference pseudo controls."""
import json
from pathlib import Path
import numpy as np

from .download import sha256_file


def load_pseudomixture_task(dataset):
    folds=[]
    if dataset=='cellbench':
        from .cellbench_task import load_cellbench_cache,split_cellbench_records,reference_validation_split
        protocol=Path('configs/cellbench-counts-pilot-v1.json');plan=json.loads(protocol.read_text())
        data,config,source=load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
        if config['author_git_commit']!=plan['source_design']['author_commit']:raise ValueError('Exact original author design required')
        for tech in plan['platforms']:
            item=data[tech];ids=np.asarray([tech+':'+r['cell_id'] for r in item['records']])
            for amount in plan['held_amounts_pg']:
                f=split_cellbench_records(item['records'],item['fractions'],amount,plan['split']);r=f['roles']
                if not f['eligible']:raise ValueError('All original8 outer folds required')
                a,b=reference_validation_split(r['reference'],f['pure_components'],[r['cell_id'] for r in item['records']],.25)
                folds.append({'name':tech+'_heldpg_'+str(amount).replace('.','p'),'counts':item['counts'],
                    'gene_ids':item['gene_ids'],'sample_ids':ids,'labels':f['nominal_fractions'],'groups':f['mix_ids'],
                    'pure_components':f['pure_components'],'inner_reference':a,'inner_calibration':r['inner_calibration'],
                    'validation':np.sort(np.r_[b,r['validation']]),'final_reference':r['reference'],
                    'final_calibration':r['final_calibration'],'query':r['evaluation']})
    elif dataset=='gse220605':
        from .independent_task import load_independent_cache
        from .adaptation_roles import independent_adaptation_roles
        protocol=Path('configs/independent-cellmix-v1.json');plan=json.loads(protocol.read_text())
        data,original,source=load_independent_cache(plan)
        for name in plan['mixtures']:
            f=original[name];r=independent_adaptation_roles(f,data['pure_components'],data['groups'],data['sample_ids'])
            inner=r['inner_training'];pure=data['pure_components']
            folds.append({'name':name,'counts':data['values'],'gene_ids':data['gene_ids'],'sample_ids':data['sample_ids'],
                'labels':data['labels'],'groups':data['groups'],'pure_components':pure,
                'inner_reference':inner[pure[inner]>=0],'inner_calibration':inner[pure[inner]<0],
                'validation':r['inner_validation'],'final_reference':f['reference'],
                'final_calibration':f['training_mixture'],'query':f['evaluation']})
    else:raise ValueError('Original CellBench/GSE220605 task required')
    if len(folds)!=(8 if dataset=='cellbench' else 6):raise ValueError('Full original task scope required')
    for fold in folds:
        ir=set(fold['inner_reference']);ic=set(fold['inner_calibration']);v=set(fold['validation']);q=set(fold['query'])
        final=set(fold['final_reference'])|set(fold['final_calibration'])
        if ir&ic or (ir|ic)&v or final&q or (ir|ic|v)!=final:
            raise ValueError('Exact disjoint inner/final/query source roles required')
    return folds,{'protocol_sha256':sha256_file(protocol),'source_config_sha256':source['config_sha256']}
