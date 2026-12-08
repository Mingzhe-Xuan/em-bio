"""Pinned complete native producers for optional source-only adaptation."""
from pathlib import Path
import json
import numpy as np
from emfm.data.download import sha256_file
from emfm.evaluation.external_baselines.io import validated_method_run
from .cache import load_prepared,validate_task


def load_native_context(prepared,prepared_status,native_root,status_root,model,code):
    code=Path(code);prepared=Path(prepared);native_root=Path(native_root)
    plan=json.loads((code/'configs/deconvolution-biological-native-frozen-v1.json').read_text())
    spec=plan['input_parent']
    if sha256_file(prepared_status)!=spec['status_sha256']:raise ValueError('Exact prepared input status SHA required')
    index,parent=load_prepared(prepared,prepared_status,spec['source'],spec['manifest_sha256'])
    if parent['job_id']!=spec['job_id'] or parent['protocol_sha256']!=spec['protocol_sha256']:
        raise ValueError('Exact complete original20 biological input job/protocol required')
    producers=json.loads((code/'configs/deconvolution-biological-native-frozen-producers-v1.json').read_text())
    if model not in producers:raise ValueError('Pinned supported complete native model required')
    source=producers[model];folder=native_root/source['run_id']
    status=Path(status_root)/('job-'+source['job_id']+'-status.json')
    if sha256_file(status)!=source['status_sha256']:raise ValueError('Exact complete native status SHA required')
    done=validated_method_run(folder,status,source['source'],source['manifest_sha256'])
    if (done['model']!=model or done['original_cases']!=20 or not done['native_loader_replay_verified']
            or not done['checkpoint_replay_verified'] or done['real_mixture_training_labels']!=0
            or done['evaluation_truth_loaded'] is not False or done['input_source']!=spec['source']
            or done['input_manifest_sha256']!=spec['manifest_sha256']
            or done['protocol_sha256']!=sha256_file(code/'configs/deconvolution-biological-native-frozen-v1.json')
            or done.get('state_panel_policy','publisher-default')!=source['state_panel_policy']):
        raise ValueError('Original query-blind complete native cache and disclosed input policy required')
    encoded=json.loads((folder/'index.json').read_text())
    def axes(rows):return [(r['dataset'],r['fold'],r['directory']) for r in rows]
    if axes(index)!=axes(encoded):raise ValueError('Exact ordered original20 case axes and seeds required')
    return index,folder,{'prepared':spec,'native':source}


def load_native_case(prepared,native_folder,item,*,state_tokens=False):
    name=item['directory']
    if Path(name).name!=name or name in ['.','..']:raise ValueError('Literal original case name required')
    with np.load(Path(prepared)/name/'task.npz',allow_pickle=False) as z:task=validate_task({k:z[k] for k in z.files})
    with np.load(Path(native_folder)/name/'views.npz',allow_pickle=False) as z:views={k:z[k] for k in z.files}
    tokens=None
    if state_tokens:
        with np.load(Path(native_folder)/name/'native_inputs.npz',allow_pickle=False) as z:tokens={k:z[k] for k in z.files}
        ids=np.asarray(tokens['token_ids']);weights=np.asarray(tokens['weights']);masks=np.asarray(tokens['masks'])
        if (set(tokens)!=set(['token_ids','weights','masks','sample_ids','protein_rows'])
                or not np.array_equal(tokens['sample_ids'],task['sample_ids']) or ids.ndim!=2
                or ids.shape!=weights.shape or ids.shape!=masks.shape or len(ids)!=len(task['sample_ids'])
                or ids.dtype.kind not in 'iu' or masks.dtype!=np.bool_ or masks[:,0].any()
                or not np.isfinite(weights).all() or np.any(weights<0) or np.any(ids<0)
                or np.asarray(tokens['protein_rows']).shape!=() or int(tokens['protein_rows'])<1
                or np.any(ids>=int(tokens['protein_rows']))):
            raise ValueError('Exact original complete captured native token rows, masks, weights and protein table required')
    return task,views,tokens


def diagnostic_entries(index):
    selected=[];seen=set()
    for position,item in enumerate(index):
        if item['dataset'] not in seen:
            selected.append((position,item));seen.add(item['dataset'])
    if seen!={'kang','baron'} or len(selected)!=2:raise ValueError('First ordered case of each original biological dataset required')
    return selected
