"""Complete observed-label screen and independently verified original-source evidence."""
import json
from pathlib import Path

from emfm.data.geneformer_embeddings import successful_record
from .evidence import _write_evidence


def bundle_partial_gate_evidence(receipt,target,*,persistent_reserve=0,maximum_payload_bytes=None):
    receipt=Path(receipt);target=Path(target);record=json.loads(receipt.read_text())
    if target.exists() or target.is_symlink() or target.with_suffix(target.suffix+'.partial').exists():
        raise FileExistsError('Refuse existing evidence or partial archive')
    root=Path(record['output']);config,done=successful_record(root)
    required={'metrics.json','summary.json'}|{'M'+str(i)+'/split.json' for i in range(1,7)}
    if (root.is_symlink() or record['source_commit']!=done['commit'] or record['job_id']!=done['job_id']
            or config['dataset']!='gse220605' or done['eligible_folds']!=6 or done['metrics']!=144
            or not done['original_full_calibration_replay_verified'] or not required<=set(done['artifacts'])
            or config['protocol']!=done['protocol'] or config['protocol_sha256']!=done['protocol_sha256']):
        raise ValueError('Independent complete original six-fold partial-gate screen required')
    metrics=json.loads((root/'metrics.json').read_text());summary=json.loads((root/'summary.json').read_text())
    groups={}
    for row in metrics:
        key=(row['family'],row['panel'],row['method']);groups.setdefault(key,[]).append(row)
    if len(metrics)!=144 or len(groups)!=24 or len(summary)!=24 or len({(r['family'],r['panel'],r['method']) for r in summary})!=24:
        raise ValueError('All144 original score rows and24 unique summaries required')
    for row in summary:
        rows=groups.get((row['family'],row['panel'],row['method']),[])
        failures=sum(r['fit_failed'] for r in rows)
        if ({r['fold'] for r in rows}!={'M'+str(i) for i in range(1,7)} or len(rows)!=6
                or row['folds']!=6 or row['failed_folds']!=failures
                or (row['macro_rmse'] is None)!=(failures>0)):
            raise ValueError('Every summary must preserve all six folds and failures')
    original=Path(config['protocol']['author_cache']['directory']);old,old_done=successful_record(original)
    if (original.is_symlink() or old_done['config_sha256']!=config['author_read_cache']['config_sha256']
            or old_done['commit']!=config['author_read_cache']['commit']
            or old_done['job_id']!=config['author_read_cache']['job_id']):
        raise ValueError('Exact independently successful original read-cache source required')
    files={'submission.json':receipt}
    for prefix,directory,item in (('screen',root,done),('original-author',original,old_done)):
        files[prefix+'/config.json']=directory/'config.json';files[prefix+'/completed.json']=directory/'completed.json'
        files[prefix+'/job-status.json']=Path('logs/job-'+item['job_id']+'-status.json')
        for name in item['artifacts']:
            relative=Path(name);path=directory/relative
            if '\\' in name or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError('Safe complete source artifact paths required')
            files[prefix+'/'+relative.as_posix()]=path
    return _write_evidence(files,target,persistent_reserve,record['source_commit'],maximum_payload_bytes,compression='deflate')
