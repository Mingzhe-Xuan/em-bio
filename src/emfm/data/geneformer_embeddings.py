"""Verify native Geneformer integration and complete label-free embedding caches."""
import json
from pathlib import Path

import numpy as np

from .download import sha256_file


def successful_record(directory):
    directory=Path(directory)
    config=json.loads((directory/'config.json').read_text())
    done=json.loads((directory/'completed.json').read_text())
    status=json.loads(Path('logs/job-'+done['job_id']+'-status.json').read_text())
    if (status['exit_code']!=0 or status['job_id']!=done['job_id']
            or status['source_commit']!=done['commit'] or config['commit']!=done['commit']
            or config['job_id']!=done['job_id'] or sha256_file(directory/'config.json')!=done['config_sha256']
            or not done['artifacts']):
        raise ValueError('Independent successful job and exact complete config required')
    for name,asset in done['artifacts'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts or name in ('config.json','completed.json'):
            raise ValueError('Safe independent artifact paths required')
        path=directory/relative
        if path.is_symlink() or path.stat().st_size!=asset['size'] or sha256_file(path)!=asset['sha256']:
            raise ValueError('Complete artifact size and SHA required')
    return config,done


def native_view_names(version):
    if version not in ('V1','V2'):raise ValueError('Exact native model version required')
    modes=('mean',) if version=='V1' else ('mean','cls')
    return tuple(mode+'-'+layer for layer in ('last','penultimate') for mode in modes)


def validate_embedding_axes(views,axes,version,variant=None,*,allow_individual_references=False):
    ids=np.asarray(axes['sample_ids']);kinds=np.asarray(axes['kinds'])
    allowed={'measured','reference-pooled'}
    if type(allow_individual_references) is not bool:raise ValueError('Explicit individual-reference row-kind policy required')
    if allow_individual_references:allowed.add('reference-individual')
    width=256 if version=='V1' else 768
    if variant is not None:
        from emfm.models.geneformer_embedding import native_variant_shape
        expected,shape=native_variant_shape(variant)
        if expected!=version:raise ValueError('Exact native publisher/tokenizer version required')
        width=shape[1]
    if (ids.ndim!=1 or len(ids)<1 or len(set(ids.tolist()))!=len(ids) or any(not str(x).strip() for x in ids)
            or kinds.shape!=ids.shape or not set(kinds.tolist())<=allowed
            or set(views)!=set(native_view_names(version))):
        raise ValueError('Exact unique complete native row axes and all fixed views required')
    for values in views.values():
        if np.asarray(values).shape!=(len(ids),width) or not np.isfinite(values).all():
            raise ValueError('All native rows and finite full-width views required')


def verify_native_gate(directory,input_done,asset_manifest,input_ids):
    config,done=successful_record(directory)
    manifest_sha=sha256_file(asset_manifest)
    version=input_done['model_version'];wanted=native_view_names(version)
    if (not done.get('native_loader_replay_verified')
            or config['input_config_sha256']!=input_done['config_sha256']
            or config['asset_manifest_sha256']!=manifest_sha or config['model_version']!=version
            or config['dataset']!=input_done['dataset']
            or config['sample_ids']!=list(input_ids)[:2]
            or set(done['maximum_native_loader_difference'])!=set(wanted)
            or not done['strict_loading']['all_serialized_tensors_retained_exactly']
            or set(done['artifacts'])!={'native_replay.npz'}):
        raise ValueError('Same complete inputs/publisher and all-view native integration required')
    with np.load(Path(directory)/'native_replay.npz',allow_pickle=False) as saved:
        replay={k:saved[k] for k in saved.files}
    variant=json.loads(Path(asset_manifest).read_text()).get('variant')
    validate_embedding_axes(replay,{'sample_ids':config['sample_ids'],'kinds':['measured']*len(config['sample_ids'])},version,variant)
    for value in done['maximum_native_loader_difference'].values():
        if not np.isfinite(value) or value<0 or value>1e-4:
            raise ValueError('Native replay must retain the fixed numerical tolerance')
    return replay,done


def load_embedding_cache(directory):
    config,done=successful_record(directory)
    if set(done['artifacts'])!={'embeddings.npz','axes.npz','loading.json'} or not done.get('native_replay_verified'):
        raise ValueError('Complete label-free embedding cache and replay required')
    with np.load(Path(directory)/'axes.npz',allow_pickle=False) as saved:axes={k:saved[k] for k in saved.files}
    with np.load(Path(directory)/'embeddings.npz',allow_pickle=False) as saved:views={k:saved[k] for k in saved.files}
    loading=json.loads((Path(directory)/'loading.json').read_text())
    clinical=config['dataset']=='morandini-raw-flow-observables'
    validate_embedding_axes(views,axes,config['model_version'],loading.get('variant'),allow_individual_references=clinical)
    if (config['dataset'] not in ('cellbench','gse220605','morandini-raw-flow-observables') or len(axes['sample_ids'])!=done['total_samples']
            or int(np.sum(axes['kinds']=='measured'))!=done['measured_samples']
            or int(np.sum(axes['kinds']=='reference-pooled'))!=done['pure_reference_pools']
            or int(np.sum(axes['kinds']=='reference-individual'))!=done.get('individual_reference_samples',0)):
        raise ValueError('Full fixed original task row scope required')
    return views,axes,config,done


def measured_views(views,axes,expected_ids):
    expected=list(expected_ids);ids=np.asarray(axes['sample_ids']);kinds=np.asarray(axes['kinds'])
    observed=ids[kinds=='measured'].tolist()
    if (len(set(expected))!=len(expected) or len(set(ids.tolist()))!=len(ids)
            or len(observed)!=len(expected) or set(observed)!=set(expected)):
        raise ValueError('Every original measured row must match by unique explicit ID')
    index={value:i for i,value in enumerate(ids.tolist())};order=[index[value] for value in expected]
    result={name:values[order] for name,values in views.items()}
    result['concatenated-native-views']=np.concatenate([result[name] for name in sorted(result)],axis=1)
    return result
