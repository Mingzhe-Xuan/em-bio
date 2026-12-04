"""Verified native token caches and unchanged outer tasks for adaptation controls."""
import json
from pathlib import Path
import numpy as np
from .download import sha256_file


def load_native_adaptation_task(dataset, representation_cache):
    if dataset=='cellbench':
        from .cellbench_task import load_cellbench_cache,split_cellbench_records,reference_validation_split
        from .cellbench_embedding import load_representation_cache
        protocol=Path('configs/cellbench-counts-pilot-v1.json');plan=json.loads(protocol.read_text())
        data,_,_=load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
        ids=[tech+':'+r['cell_id'] for tech in plan['platforms'] for r in data[tech]['records']]
        arrays,_,config,done=load_representation_cache(representation_cache,sha256_file(protocol),ids)
        folds={};targets=[];groups=[];offset=0
        for tech in plan['platforms']:
            item=data[tech]
            for amount in plan['held_amounts_pg']:
                fold=split_cellbench_records(item['records'],item['fractions'],amount,plan['split'])
                if not fold['eligible']:raise ValueError('All original outer folds required')
                roles=fold['roles'];a,b=reference_validation_split(roles['reference'],fold['pure_components'],[r['cell_id'] for r in item['records']],.25)
                folds[tech+'_heldpg_'+str(amount).replace('.','p')]={
                    'inner_training':offset+np.sort(np.concatenate([a,roles['inner_calibration']])),
                    'inner_validation':offset+np.sort(np.concatenate([b,roles['validation']])),
                    'final_training':offset+np.sort(np.concatenate([roles['reference'],roles['final_calibration']])),
                    'evaluation':offset+roles['evaluation']}
            targets.extend(fold['nominal_fractions'])
            # Source mix1/mix2 share the same nominal physical composition.
            groups.extend(['balanced' if m in ('1','2') else m for m in fold['mix_ids']]);offset+=len(item['records'])
        labels=np.asarray(targets);groups=np.asarray(groups)
    elif dataset=='gse220605':
        from .independent_task import load_independent_cache
        from .independent_embedding import load_independent_representation
        from .adaptation_roles import independent_adaptation_roles
        protocol=Path('configs/independent-cellmix-v1.json');plan=json.loads(protocol.read_text());data,outer,_=load_independent_cache(plan)
        ids=data['sample_ids'].tolist();arrays,_,config,done=load_independent_representation(representation_cache,sha256_file(protocol),ids)
        labels=data['labels'];groups=data['groups']
        folds={m:independent_adaptation_roles(f,data['pure_components'],groups,ids) for m,f in outer.items()}
    else:raise ValueError('Frozen CellBench or GSE220605 task required')
    if not config.get('save_native_inputs'):raise ValueError('Actual captured native tokens required')
    p=Path(representation_cache)/'native_inputs.npz';r=done['artifacts']['native_inputs.npz']
    if p.stat().st_size!=r['size'] or sha256_file(p)!=r['sha256']:raise ValueError('Exact token artifact integrity required')
    with np.load(p,allow_pickle=False) as z:tokens={k:z[k] for k in z.files}
    np.testing.assert_array_equal(tokens['cell_ids'],ids)
    for fold in folds.values():
        inner=set(fold['inner_training']);validation=set(fold['inner_validation']);final=set(fold['final_training']);query=set(fold['evaluation'])
        if inner&validation or inner|validation!=final or final&query:raise ValueError('Exact training/validation/final/query roles required')
    return {'labels':labels,'groups':groups,'folds':folds,'tokens':tokens,'arrays':arrays,
            'sample_ids':np.asarray(ids),'source_protocol_sha256':sha256_file(protocol),'cache_config':config,'cache_done':done}
