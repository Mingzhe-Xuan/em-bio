"""Reuse only independently verified, label-free original EMixed read weights."""
from pathlib import Path
import json
import numpy as np

from .download import sha256_file
from .geneformer_embeddings import successful_record


FAMILIES=('emixed-author-native','same-likelihood-converged')


def load_original_read_weights(directory,tasks,parent_protocol,metadata,expected_config_sha,source_manifest,components):
    directory=Path(directory);config,done=successful_record(directory)
    consumed={'M'+str(i)+'/'+name for i in range(1,7) for name in ('predictions.npz','split.json')}
    if (config['dataset']!='gse220605' or done['eligible_folds']!=6 or len(tasks)!=6
            or {t['fold'] for t in tasks}!={'M'+str(i) for i in range(1,7)}
            or done['config_sha256']!=expected_config_sha or config['parent_protocol_sha256']!=sha256_file(parent_protocol)
            or config['source_manifest_sha256']!=sha256_file(source_manifest)
            or config['source_config']['config_sha256']!=metadata['source']['config_sha256']
            or done['unique_raw_author_fits']!=18 or done['native_process_calls']!=1
            or not consumed<=set(done['artifacts'])):
        raise ValueError('Exact independently successful original six-fold author read cache required')
    reference=tasks[0]['reference'];weights={f:{} for f in FAMILIES};calibrated={};all_query_ids=[]
    for task in tasks:
        if (task['source']!='gse220605' or not np.array_equal(task['reference'],reference)
                or len(task['evaluation'])!=3 or len(task['calibration'])!=15):
            raise ValueError('Same original pure signature and all six composition-held-out roles required')
        expected_ids=[str(s) for s in task['ids'][task['evaluation']]];all_query_ids.extend(expected_ids)
        split=json.loads((directory/task['fold']/'split.json').read_text())
        for role in ('reference','calibration','evaluation'):
            if split[role]!=task['ids'][task[role]].tolist():raise ValueError('Exact original cached source roles required')
        path=directory/task['fold']/'predictions.npz'
        with np.load(path,allow_pickle=False) as saved:
            wanted={f+suffix for f in FAMILIES for suffix in ('_read','_matched-calibration')}|{'cell_ids','nominal_fractions'}
            if set(saved.files)!=wanted or saved['cell_ids'].tolist()!=expected_ids:
                raise ValueError('Exact original query IDs and source output schema required')
            calibrated[task['fold']]={}
            for family in FAMILIES:
                q=saved[family+'_read'];p=saved[family+'_matched-calibration']
                for values in (q,p):
                    if (values.shape!=(3,components) or not np.isfinite(values).all() or np.any(values<0)
                            or not np.allclose(values.sum(axis=1),1,atol=1e-8,rtol=0)):
                        raise ValueError('Complete finite original read/calibrated source rows required')
                for sample,row in zip(expected_ids,q):
                    if sample in weights[family]:raise ValueError('Every original mixed sample must appear exactly once')
                    weights[family][sample]=row
                calibrated[task['fold']][family]=p
    if len(set(all_query_ids))!=18 or any(str(i) not in weights[FAMILIES[0]] for t in tasks for i in t['ids'][t['calibration']]):
        raise ValueError('All18 original mixed libraries must cover every permitted calibration/query role')
    return weights,calibrated,{'config_sha256':done['config_sha256'],'commit':done['commit'],'job_id':done['job_id'],
                                'author_source':config['author_source'],'source_config':config['source_config']}
