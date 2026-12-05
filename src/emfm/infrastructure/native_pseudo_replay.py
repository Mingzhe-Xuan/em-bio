"""Complete native pseudo readout replay evidence, retaining reconstructible training caches on server."""
import json
import math
from pathlib import Path

from emfm.data.download import sha256_file
from emfm.data.geneformer_embeddings import successful_record
from .evidence import _write_evidence


def bundle_native_pseudo_replay(receipt,target,*,persistent_reserve=0,maximum_payload_bytes=None):
    receipt=Path(receipt);target=Path(target);record=json.loads(receipt.read_text())
    if target.exists() or target.is_symlink() or target.with_suffix(target.suffix+'.partial').exists():
        raise FileExistsError('Refuse existing replay archive or incoming archive')
    root=Path(record['output']);config,done=successful_record(root);dataset=config['dataset']
    views={'mean-last','mean-penultimate','cls-last','cls-penultimate','concatenated-native-views'}
    expected={'gse220605':6,'cellbench':8}.get(dataset)
    publisher=Path('configs/geneformer-v2-104m-cancer-assets.json');protocol=Path('configs/pseudomixture-readout-v1.json')
    if (expected is None or root.is_symlink() or record['source_commit']!=done['commit'] or record['job_id']!=done['job_id']
            or record['dataset']!=dataset or config['family']!=record['family'] or config['family']!='geneformer-cancer104m'
            or done['family']!=config['family'] or done['eligible_folds']!=expected
            or config['publisher_variant']!='Geneformer-V2-104M_CLcancer' or done['publisher_variant']!=config['publisher_variant']
            or config['publisher_manifest_sha256']!=sha256_file(publisher) or done['publisher_manifest_sha256']!=sha256_file(publisher)
            or config['protocol_sha256']!=sha256_file(protocol) or done['protocol_sha256']!=record['protocol_sha256']
            or done['protocol_sha256']!=config['protocol_sha256'] or set(config['feature_views'])!=views
            or not done['native_pseudo_author_replay_verified']
            or not {'metrics.json','native_pseudo_gate.json','native_pseudo_author_replay.npz'}<=set(done['artifacts'])):
        raise ValueError('Independent complete original6/8 native cancer pseudo-control required')
    gate=json.loads((root/'native_pseudo_gate.json').read_text())
    if not gate['same_token_author_extractor_replay']:raise ValueError('Generated-token author extractor replay required')
    rows=json.loads((root/'metrics.json').read_text());folds={r['fold'] for r in rows};methods=views|{'native-inner-selected'}
    if (len(folds)!=expected or len(rows)!=expected*len(methods)
            or any(not r['checkpoint_replay_verified'] for r in rows)
            or any(type(r['nominal_fraction_macro_mse']) not in (int,float) or not math.isfinite(r['nominal_fraction_macro_mse']) or r['nominal_fraction_macro_mse']<0 for r in rows)
            or (dataset=='gse220605' and folds!={'M'+str(i) for i in range(1,7)})):
        raise ValueError('All original outer folds and every fixed/inner-selected prediction required')
    excluded=set()
    for fold in folds:
        current=[r['model'] for r in rows if r['fold']==fold]
        if len(current)!=len(methods) or set(current)!=methods:raise ValueError('Every fixed native view retained exactly once per fold')
        names={'head.npz','predictions.npz','split.json','selection.json','calibration.json','fixed_view_predictions.npz','fixed_view_calibrations.json'}
        names|={v+'_head.npz' for v in views}
        names|={stem+suffix for stem in ('inner','final') for suffix in ('_features.npz','_recipes.npz','_synthesis.json')}
        if not {fold+'/'+name for name in names}<=set(done['artifacts']):raise ValueError('Complete replay checkpoints, labels, recipes and source caches required')
        excluded.update(fold+'/'+stem+'_features.npz' for stem in ('inner','final'))
    parent=Path(config['representation_cache']);pc,pd=successful_record(parent)
    if (parent.is_symlink() or not parent.resolve().is_relative_to(Path.cwd().resolve())
            or pd['config_sha256']!=config['representation_config_sha256'] or pc['dataset']!=dataset
            or pc['asset_manifest_sha256']!=sha256_file(publisher) or not pd['native_replay_verified']):
        raise ValueError('Exact independently verified complete measured feature cache required')
    if not {'embeddings.npz','axes.npz','loading.json'}<=set(pd['artifacts']):raise ValueError('Complete measured features, axes and native loading record required')
    native=Path(pc['integration_directory']);nc,nd=successful_record(native)
    if (native.is_symlink() or not native.resolve().is_relative_to(Path.cwd().resolve())
            or nd['config_sha256']!=config['measured_native_gate_config_sha256'] or nd['config_sha256']!=pc['integration_config_sha256']
            or nc['asset_manifest_sha256']!=sha256_file(publisher) or nc['dataset']!=dataset
            or not nd['native_loader_replay_verified'] or 'native_replay.npz' not in nd['artifacts']):
        raise ValueError('Exact independently successful measured author-loader gate required')
    files={'submission.json':receipt,'publisher-assets.json':publisher,'pseudo-protocol.json':protocol}
    for prefix,directory,item,omitted in (('producer',root,done,excluded),('measured',parent,pd,set()),('native',native,nd,set())):
        files[prefix+'/config.json']=directory/'config.json';files[prefix+'/completed.json']=directory/'completed.json'
        files[prefix+'/job-status.json']=Path('logs/job-'+item['job_id']+'-status.json')
        for name in item['artifacts']:
            path=directory/name
            if '\\' in name or not path.resolve().is_relative_to(directory.resolve()):raise ValueError('Safe exact source artifact paths required')
            if name not in omitted:files[prefix+'/'+name]=path
    policy=target.parent/'retained-source-caches.json'
    with policy.open('x') as f:json.dump({'scope':'Compact deployment replay evidence, not a copy of every producer byte. All original artifacts were SHA-verified and remain unchanged on server.',
        'retained_reconstructible_training_features':[{'source':str((root/name).resolve()),'name':name,**done['artifacts'][name]} for name in sorted(excluded)],
        'reconstruction':'Original pure-reference IDs, recipes/count and token digests, frozen source/protocol/publisher weights remain available. All heads/query truth/predictions and complete measured features are included.'},f,indent=2)
    files['retained-source-caches.json']=policy
    result=_write_evidence(files,target,persistent_reserve,record['source_commit'],maximum_payload_bytes,compression='deflate')
    return {**result,'evidence_kind':'single-native-pseudo-deployment-replay','complete_producer_bytes_copied':False,
            'all_producer_artifacts_verified':True,'reconstructible_training_caches_retained_on_server':len(excluded)}
