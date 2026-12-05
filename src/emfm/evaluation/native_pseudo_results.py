"""Independent numerical replay and complete small prediction evidence."""
import json
from pathlib import Path
import zipfile

import numpy as np

from emfm.data.download import sha256_file
from emfm.data.geneformer_embeddings import successful_record,load_embedding_cache,measured_views
from emfm.data.pseudomixture_task import load_pseudomixture_task
from emfm.data.independent_task import logratio_source_yields
from emfm.models.synthetic_readout import predict_synthetic_head
from emfm.models.count_mixture import rna_fractions_from_read_weights
from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
from emfm.infrastructure.evidence import _write_evidence


def _npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def audit_native_pseudo_results(receipt,output,plan,*,persistent_reserve,device='cpu'):
    output=Path(output)
    if output.exists() and {p.name for p in output.iterdir()}-{'config.json'}:
        raise FileExistsError('Refuse existing audit outputs')
    output.mkdir(parents=True,exist_ok=True)
    if (plan['prediction_atol']!=1e-6 or plan['prediction_rtol']!=1e-6 or plan['metric_atol']!=1e-12
            or plan['maximum_payload_bytes']!=16*1024**2 or device not in ('cpu','cuda')):
        raise ValueError('Original checkpoint/metric tolerances and bounded evidence scope required')
    record=json.loads(Path(receipt).read_text());root=Path(record['output']);c,d=successful_record(root)
    dataset=c['dataset'];expected={'cellbench':8,'gse220605':6}.get(dataset)
    assets=Path(plan['publisher_assets']);publisher=json.loads(assets.read_text())
    if (expected is None or c['family']!='geneformer-cancer104m' or d['family']!=c['family']
            or d['commit']!=record['source_commit'] or d['job_id']!=record['job_id']
            or c['publisher_variant']!='Geneformer-V2-104M_CLcancer' or publisher['variant']!=c['publisher_variant']
            or c['publisher_manifest_sha256']!=sha256_file(assets) or d['eligible_folds']!=expected
            or c['protocol_sha256']!=plan['pseudo_protocol_sha256'] or sha256_file(plan['pseudo_protocol'])!=plan['pseudo_protocol_sha256']
            or not d['native_pseudo_author_replay_verified'] or not json.loads((root/'native_pseudo_gate.json').read_text())['same_token_author_extractor_replay']):
        raise ValueError('Complete independently successful original cancer-native control required')
    anchor=plan['source_evidence'][dataset];ar=json.loads(Path(anchor['receipt']).read_text())
    ac,ad=successful_record(ar['output']);original=Path(ad['bundle']['path'])
    if (ad['commit']!=ar['source_commit'] or ad['job_id']!=ar['job_id'] or ad['config_sha256']!=anchor['packager_config_sha256']
            or ad['bundle']['sha256']!=anchor['bundle_sha256'] or sha256_file(original)!=anchor['bundle_sha256']
            or ad['bundle']['source_commit']!=d['commit'] or not ad['bundle']['all_producer_artifacts_verified']
            or ac['submission_sha256']!=sha256_file(receipt)):
        raise ValueError('Exact pre-observed independent source evidence anchor required')
    with zipfile.ZipFile(original) as archive:
        anchored={prefix+'/'+name:archive.read(prefix+'/'+name) for prefix in ('producer','measured','native') for name in ('config.json','completed.json')}
        if ((root/'config.json').read_bytes()!=anchored['producer/config.json']
                or (root/'completed.json').read_bytes()!=anchored['producer/completed.json']):
            raise ValueError('Current producer manifests differ from immutable independently packaged source')
    verified_model={}
    for asset in publisher['assets']:
        name=asset['filename'];path=Path(plan['model_directory'])/name
        if Path(name).name!=name or path.is_symlink() or path.stat().st_size!=asset['size'] or sha256_file(path)!=asset['sha256']:
            raise ValueError('Full retained original publisher assets must remain valid')
        verified_model[name]={'size':asset['size'],'sha256':asset['sha256'],'source':str(path.resolve())}
    folds,source=load_pseudomixture_task(dataset)
    if len(folds)!=expected or c['source']!=source or sha256_file(plan['task_protocols'][dataset])!=source['protocol_sha256']:
        raise ValueError('Exact unchanged original dataset/protocol/complete outer folds required')
    parent=Path(c['representation_cache']);views,axes,pc,pd=load_embedding_cache(parent)
    gate=Path(pc['integration_directory']);gc,gd=successful_record(gate)
    if any((directory/name).read_bytes()!=anchored[prefix+'/'+name] for prefix,directory in (('measured',parent),('native',gate)) for name in ('config.json','completed.json')):
        raise ValueError('Measured/native source manifests differ from immutable independent evidence')
    if (pc['dataset']!=dataset or gc['dataset']!=dataset
            or pd['config_sha256']!=c['representation_config_sha256'] or pc['asset_manifest_sha256']!=sha256_file(assets)
            or gd['config_sha256']!=c['measured_native_gate_config_sha256'] or not gd['native_loader_replay_verified']
            or gd['config_sha256']!=pc['integration_config_sha256'] or gc['asset_manifest_sha256']!=sha256_file(assets)):
        raise ValueError('Exact successful measured representation and author-loader parents required')
    ids=list(dict.fromkeys(str(s) for f in folds for s in f['sample_ids']));spaces=measured_views(views,axes,ids)
    if set(spaces)!=set(c['feature_views']):raise ValueError('Every original fixed feature view required')
    index={s:i for i,s in enumerate(ids)};rows=json.loads((root/'metrics.json').read_text())
    methods=set(spaces)|{'native-inner-selected'}
    if (len(rows)!=expected*len(methods) or len({(r['fold'],r['model']) for r in rows})!=len(rows)
            or {r['fold'] for r in rows}!={f['name'] for f in folds}
            or any({r['model'] for r in rows if r['fold']==f['name']}!=methods for f in folds)):
        raise ValueError('Every original fixed and inner-selected result must be present exactly once')
    files={'submission.json':Path(receipt),'publisher-assets.json':assets,'pseudo-protocol.json':Path(plan['pseudo_protocol']),
           'task-protocol.json':Path(plan['task_protocols'][dataset]),'source-evidence-receipt.json':Path(anchor['receipt']),
           'source-evidence-config.json':Path(ar['output'])/'config.json','source-evidence-completed.json':Path(ar['output'])/'completed.json',
           'source-evidence-status.json':Path('logs/job-'+ar['job_id']+'-status.json')};checks=[]
    for fold in folds:
        name=fold['name'];folder=root/name;query=fold['query'];cal=fold['final_calibration'];sample_ids=fold['sample_ids']
        stored_roles=json.loads((folder/'split.json').read_text())
        roles={k:sample_ids[fold[k]].tolist() for k in ('inner_reference','inner_calibration','validation','final_reference','final_calibration','query')}
        if roles!=stored_roles:raise ValueError('Every original role and literal source sample must match')
        saved=_npz(folder/'predictions.npz');fixed=_npz(folder/'fixed_view_predictions.npz')
        np.testing.assert_array_equal(saved['sample_ids'],sample_ids[query])
        np.testing.assert_array_equal(saved['nominal_fractions'],fold['labels'][query])
        np.testing.assert_array_equal(saved['composition_groups'],fold['groups'][query])
        selection=json.loads((folder/'selection.json').read_text());gains=json.loads((folder/'fixed_view_calibrations.json').read_text())
        if set(selection['per_view_selected'])!=set(spaces) or selection['selected']!=min(selection['choices'],key=lambda x:x['validation_macro_mse']):
            raise ValueError('Original inner-only choices and all fixed view selections required')
        chosen=selection['selected']['view'];position=[index[str(s)] for s in sample_ids[np.r_[cal,query]]]
        selected_prediction=None
        for view in spaces:
            head=_npz(folder/(view+'_head.npz'));choice=selection['per_view_selected'][view]
            if choice!=min((v for v in selection['choices'] if v['view']==view),key=lambda x:x['validation_macro_mse']):
                raise ValueError('Fixed view hyperparameters must follow original inner selection')
            for field in ('width','steps','learning_rate'):
                if np.asarray(head[field]).item()!=choice[field]:raise ValueError('Exact selected numerical head required')
            read=predict_synthetic_head(spaces[view][position],head,device=device)
            gain=(source_yield_calibration(read[:len(cal)],fold['labels'][cal],1e-8) if dataset=='cellbench' else
                  logratio_source_yields(read[:len(cal)],fold['labels'][cal],fold['groups'][cal],1e-8))
            np.testing.assert_allclose(gain['relative_source_yields'],gains[view]['relative_source_yields'],atol=1e-6,rtol=1e-6)
            prediction=rna_fractions_from_read_weights(read[len(cal):],gain['relative_source_yields'])
            np.testing.assert_allclose(read[len(cal):],fixed[view+'_read_fractions'],atol=1e-6,rtol=1e-6)
            np.testing.assert_allclose(prediction,fixed[view],atol=1e-6,rtol=1e-6)
            metric=next(r for r in rows if r['fold']==name and r['model']==view)
            mse=fraction_mse(fixed[view],fold['labels'][query],fold['groups'][query])
            if (not metric['checkpoint_replay_verified'] or not np.isfinite(mse)
                    or abs(mse-metric['nominal_fraction_macro_mse'])>1e-12
                    or abs(np.sqrt(mse)-metric['nominal_fraction_macro_rmse'])>1e-12):
                raise ValueError('Independent original-truth metrics must reproduce exactly')
            checks.append({'fold':name,'model':view,'macro_mse':mse,'prediction_max_abs_difference':float(np.max(np.abs(prediction-fixed[view]))),
                           'checkpoint_replayed':True,'metric_recomputed':True})
            if view==chosen:
                selected_prediction=fixed[view]
                restored=_npz(folder/'head.npz')
                if set(restored)!=set(head) or any(not np.array_equal(restored[k],head[k]) for k in head):
                    raise ValueError('Inner-selected checkpoint must exactly equal its declared fixed head')
                np.testing.assert_allclose(saved['read_fractions'],fixed[view+'_read_fractions'],atol=0,rtol=0)
                if json.loads((folder/'calibration.json').read_text())!=gains[view]:raise ValueError('Inner-selected calibration must match fixed head')
        np.testing.assert_allclose(saved['nominal_predictions'],selected_prediction,atol=0,rtol=0)
        mse=fraction_mse(saved['nominal_predictions'],fold['labels'][query],fold['groups'][query])
        metric=next(r for r in rows if r['fold']==name and r['model']=='native-inner-selected')
        if (abs(metric['nominal_fraction_macro_mse']-mse)>1e-12
                or abs(metric['nominal_fraction_macro_rmse']-np.sqrt(mse))>1e-12 or not metric['checkpoint_replay_verified']):
            raise ValueError('Complete inner-selected metric must reproduce from original query truth')
        checks.append({'fold':name,'model':'native-inner-selected','macro_mse':mse,'checkpoint_replayed':True,'metric_recomputed':True})
        for item in ('predictions.npz','fixed_view_predictions.npz','split.json','selection.json','calibration.json','fixed_view_calibrations.json','inner_recipes.npz','final_recipes.npz'):
            files['producer/'+name+'/'+item]=folder/item
    retained=[]
    for prefix,directory,item in (('producer',root,d),('measured',parent,pd),('native',gate,gd)):
        for name in ('config.json','completed.json'):files[prefix+'/'+name]=directory/name
        files[prefix+'/job-status.json']=Path('logs/job-'+item['job_id']+'-status.json')
        for name,asset in item['artifacts'].items():
            path=directory/name
            if '\\' in name or not path.resolve().is_relative_to(directory.resolve()):raise ValueError('Safe source artifact paths required')
            retained.append({'source':str(path.resolve()),'name':prefix+'/'+name,**asset,'included':prefix+'/'+name in files})
    for name in ('metrics.json','native_pseudo_gate.json','native_pseudo_author_replay.npz'):files['producer/'+name]=root/name
    for name in pd['artifacts']:
        if name!='embeddings.npz':files['measured/'+name]=parent/name
    for name in gd['artifacts']:files['native/'+name]=gate/name
    included=set(files)
    for r in retained:r['included']=r['name'] in included
    audit={'dataset':dataset,'source_commit':d['commit'],'producer_job_id':d['job_id'],'original_folds':expected,
        'every_fixed_and_selected_checkpoint_replayed':True,'all_metrics_recomputed_from_original_truth':True,
        'checks':checks,'verified_publisher_assets':verified_model,'device':device,'prediction_atol':1e-6,'prediction_rtol':1e-6,'metric_atol':1e-12,
        'complete_deployment_backup':False,'scope':plan['scope']}
    audit['immutable_source_evidence_sha256']=anchor['bundle_sha256']
    (output/'numeric-audit.json').write_text(json.dumps(audit,indent=2))
    (output/'retained-source-index.json').write_text(json.dumps(retained,indent=2))
    files['numeric-audit.json']=output/'numeric-audit.json';files['retained-source-index.json']=output/'retained-source-index.json'
    bundle=_write_evidence(files,output/'audited-predictions.zip',persistent_reserve,d['commit'],plan['maximum_payload_bytes'],compression='deflate')
    return {**bundle,'evidence_kind':'complete-independent-prediction-audit','complete_deployment_backup':False,
            'all_checkpoints_verified_and_retained_on_server':True,'all_original_predictions_included':True,'numeric_checks':len(checks)}
