"""Explicit original316 frozen extension; default twenty pipelines stay unchanged."""
from pathlib import Path
import re

PROFILE='original316-v1'
MODEL='geneformer-original316'
METHOD=MODEL+'|frozen'
VIEWS={'mean-last','mean-penultimate','cls-last','cls-penultimate','concatenated-native-views'}


def worker_options(model,adaptation,profile=None,directory=None):
    if profile is None:
        if model==MODEL or directory is not None:
            raise ValueError('Original316 timing requires its explicit extension profile')
        return {}
    if profile!=PROFILE or model!=MODEL or adaptation!='frozen':
        raise ValueError('Original316 extension supports only the original frozen pipeline')
    from emfm.models.biological_fm.encoding import resolve_model_spec
    resolve_model_spec(model,extra_model_profile=profile,model_directory=directory)
    return {'extra_model_profile':profile,'model_directory':directory}


def owned_directory(directory,root):
    path=Path(directory);expected=Path(root)/'models/geneformer-v2-316m-external-v1'
    if (not path.is_absolute() or '..' in path.parts or path.is_symlink() or not path.is_dir()
            or path.resolve()!=expected):
        raise ValueError('Exact original owned persistent316M model directory required')
    return str(path)


def validate_producer(extension,spec,done,encoded,prepared_index,prepared,directory):
    fixed=extension['producer']
    if (extension['profile']!=PROFILE or extension['method']!=METHOD or spec['source']!=fixed['source']
            or Path(spec['directory']).name!=fixed['run_id'] or Path(spec['status']).name!='job-'+fixed['job_id']+'-status.json'
            or done['job_id']!=fixed['job_id'] or done['source_commit']!=fixed['source']
            or done['model']!=MODEL or done.get('extra_model_profile')!=PROFILE
            or done['protocol_sha256']!=extension['native_plan_sha256'] or done['original_cases']!=20
            or done['evaluation_truth_loaded'] is not False or done['real_mixture_training_labels']!=0
            or done['native_loader_replay_verified'] is not True or done['checkpoint_replay_verified'] is not True
            or done['input_source']!=prepared['source'] or done['input_manifest_sha256']!=prepared['manifest_sha256']
            or done.get('model_directory')!=directory or done.get('state_panel_policy')!='publisher-default'):
        raise ValueError('Exact complete original316 producer, budget, input roles and native replay required')
    axes=lambda rows:[(r['dataset'],r['fold'],r['directory']) for r in rows]
    if (len(encoded)!=20 or axes(encoded)!=axes(prepared_index)
            or any(not r['checkpoint_replay_verified'] or len(r['native_views'])!=len(VIEWS) or set(r['native_views'])!=VIEWS for r in encoded)):
        raise ValueError('All original20 ordered cases and every native316M view required')


def validate_timing_declaration(methods,config):
    profile=config.get('native_extension_profile')
    if METHOD not in methods and profile is None:return
    if (methods!=[METHOD] or profile!=PROFILE
            or not re.fullmatch(r'[0-9a-f]{64}',config.get('native_extension_protocol_sha256',''))
            or not config.get('native_extension_model_directory')):
        raise ValueError('Separate explicitly declared original316 timing scope required')
