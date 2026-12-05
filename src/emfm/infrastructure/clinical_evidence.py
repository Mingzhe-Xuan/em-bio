"""Complete original clinical readout controls and their count-cache replay inputs."""
import json
import math
from pathlib import Path

from emfm.data.download import sha256_file
from emfm.data.geneformer_embeddings import successful_record
from .evidence import _write_evidence


def bundle_clinical_classical(receipt,target,*,persistent_reserve):
    record=json.loads(Path(receipt).read_text());root=Path(record['output'])
    config,done=successful_record(root);plan=config['plan'];protocol_path=Path(plan['protocol'])
    protocol=json.loads(protocol_path.read_text());parent=Path(config['input_directory'])
    pc,pd=successful_record(parent);roles=json.loads((parent/'donor-roles.json').read_text())
    if (root.is_symlink() or parent.is_symlink() or done['commit']!=record['source_commit']
            or done['job_id']!=record['job_id'] or done['family']!='classical-raw-flow-observables'
            or config['family']!=done['family'] or sha256_file(config['plan_path'])!=config['plan_sha256']
            or sha256_file(protocol_path)!=config['protocol_sha256'] or config['protocol_sha256']!=plan['protocol_sha256']
            or pc['protocol_sha256']!=config['protocol_sha256'] or pd['config_sha256']!=config['input_config_sha256']
            or config['input_config_sha256']!=plan['input_config_sha256'] or not pd['count_cache_replay_verified']
            or pd['model_prediction_fit_performed'] or not done['all_numeric_heads_replayed']
            or len(roles)!=protocol['outer_split']['folds'] or done['eligible_folds']!=len(roles)
            or done['heldout_donors_per_budget']!=protocol['expected_counts']['paired_subjects']):
        raise ValueError('Complete independently successful exact clinical control and original input source required')
    native=json.loads((root/'native-emixed.json').read_text())
    if not native['source'].get('core_executed_without_edits'):
        raise ValueError('Unmodified pinned author EMixed execution required')
    budgets={protocol['label_budget']['primary'],*protocol['label_budget']['secondary']}
    methods={'count-em','same-objective-direct','emixed-rna','raw-expression','training-mean'}
    rows=json.loads((root/'metrics.json').read_text())
    if (set(done['label_budgets'])!=budgets or len(rows)!=len(roles)*len(budgets)*len(methods)
            or done['metrics_rows']!=len(rows)):
        raise ValueError('All original clinical folds, budgets and fixed baseline families required')
    for role in roles:
        for budget in budgets:
            group=[r for r in rows if r['fold']==role['fold'] and r['label_subjects']==budget]
            if (len(group)!=len(methods) or {r['model'] for r in group}!=methods
                    or any(not r['checkpoint_replay_verified'] or r['query_subjects']!=len(role['query'])
                           or not math.isfinite(r['mean_squared_error']) or r['mean_squared_error']<0 for r in group)):
                raise ValueError('Every declared fixed method and finite held-out result must be retained')
            folder=role['fold']+'/'+str(budget)+'/'
            required={folder+n for n in ('predictions.npz','selection.json','roles.json')}
            required|={folder+name+'-head.npz' for name in methods-{'training-mean'}}
            if not required<=set(done['artifacts']):raise ValueError('Complete numerical checkpoints and predictions required')
    files={'submission.json':Path(receipt),'protocol.json':protocol_path,'model-plan.json':Path(config['plan_path'])}
    for prefix,directory,item in (('producer',root,done),('inputs',parent,pd)):
        files[prefix+'/config.json']=directory/'config.json';files[prefix+'/completed.json']=directory/'completed.json'
        files[prefix+'/job-status.json']=Path('logs/job-'+item['job_id']+'-status.json')
        for name in item['artifacts']:
            path=directory/name
            if '\\' in name or not path.resolve().is_relative_to(directory.resolve()):raise ValueError('Safe exact artifact paths required')
            files[prefix+'/'+name]=path
    return _write_evidence(files,Path(target),persistent_reserve,record['source_commit'],256*1024**2,compression='deflate')
