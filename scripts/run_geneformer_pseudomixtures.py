"""Full original8/6-fold native pseudo-supervision with training-only selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def write(path,value):path.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist()))


def main():
    started=perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('cellbench','gse220605'),required=True)
    p.add_argument('--representation-cache',type=Path,required=True);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--asset-manifest',type=Path,required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--protocol',type=Path,default=Path('configs/pseudomixture-readout-v1.json'))
    p.add_argument('--durable-budget',type=Path,default=Path('configs/durable-output-phase-v1.json'))
    p.add_argument('--storage-root',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Real native pseudo encoding/training requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):p.error('Safe basename run ID required')
    import numpy as np
    import torch
    from emfm.data.download import sha256_file
    from emfm.data.pseudomixture_task import load_pseudomixture_task
    from emfm.data.pseudomixture import select_pure_references,pseudomixture_batches
    from emfm.data.geneformer_embeddings import load_embedding_cache,measured_views,verify_native_gate
    from emfm.data.geneformer_inputs import load_native_token_cache
    from emfm.data.resource_budget import bounded_output_reservation
    from emfm.data.independent_task import logratio_source_yields
    from emfm.models.pseudo_geneformer import NativePseudoGeneformer
    from emfm.models.synthetic_readout import fit_synthetic_heads,predict_synthetic_head
    from emfm.models.deconvolution_baselines import source_yield_calibration,fraction_mse
    from emfm.models.count_mixture import rna_fractions_from_read_weights
    if args.device=='cuda' and torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    plan=json.loads(args.protocol.read_text());folds,source=load_pseudomixture_task(args.dataset)
    views,axes,encoding,encoded=load_embedding_cache(args.representation_cache)
    manifest=json.loads(args.asset_manifest.read_text());variant=manifest['variant']
    version={'Geneformer-V1-10M':'V1','Geneformer-V2-104M_CLcancer':'V2'}.get(variant)
    family={'Geneformer-V1-10M':'geneformer-v1','Geneformer-V2-104M_CLcancer':'geneformer-cancer104m'}.get(variant)
    if (version is None or encoding['dataset']!=args.dataset or encoding['source']!=source
            or encoding['model_version']!=version or encoding['asset_manifest_sha256']!=sha256_file(args.asset_manifest)
            or plan['schema_version']!=1 or args.dataset not in plan['datasets'] or family not in plan['models']):
        raise ValueError('Exact original task, supported native publisher and source representation required')
    _,token_axes,_,token_done=load_native_token_cache(encoding['input_directory'])
    _,gate=verify_native_gate(encoding['integration_directory'],token_done,args.asset_manifest,token_axes['sample_ids'])
    if gate['config_sha256']!=encoding['integration_config_sha256']:raise ValueError('Exact independent measured native-loader gate required')
    ids=list(dict.fromkeys(str(i) for f in folds for i in f['sample_ids']));spaces=measured_views(views,axes,ids)
    index={s:i for i,s in enumerate(ids)};widths={k:v.shape[1] for k,v in spaces.items()}
    bound=len(folds)*(2*plan['synthesis']['samples']*sum(widths.values())*4+
        4*(sum(widths.values())+max(widths.values())+len(widths)+1)*max(plan['head']['hidden_widths'])+
        16*(sum(widths.values())+max(widths.values()))+8*1024**2)
    from emfm.infrastructure.persistent_workspace import validated_persistent_root,persistent_task_output
    budget_plan=json.loads(args.durable_budget.read_text())
    filesystem=validated_persistent_root(Path.cwd(),args.storage_root) if args.storage_root else Path('.')
    reservation=bounded_output_reservation(budget_plan,'native-pseudomixture-control',bound,shutil.disk_usage(filesystem).free)
    storage=None
    if args.storage_root:
        output,storage=persistent_task_output(Path.cwd(),args.storage_root,'native-pseudomixture-control',args.run_id,
            estimated_output_bytes=bound,scratch_bytes=budget_plan['scratch_bytes'])
        reservation['reserve_bytes']=max(reservation['reserve_bytes'],storage['reserve_bytes'])
        reservation['required_free_bytes']=max(reservation['required_free_bytes'],storage['required_free_bytes'])
    else:
        output=Path('runs/native-pseudomixture-control')/args.run_id;output.mkdir(parents=True,exist_ok=False)
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    encoder=NativePseudoGeneformer(args.model_dir,args.asset_manifest,output,batch_size=4)
    if encoder.version!=version:raise ValueError('Exact native pseudo/measurement encoder version required')
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':args.dataset,
        'family':family,'publisher_variant':variant,'source':source,'protocol_sha256':sha256_file(args.protocol),'protocol':plan,
        'publisher_manifest_sha256':sha256_file(args.asset_manifest),'representation_cache':str(args.representation_cache),
        'representation_config_sha256':encoded['config_sha256'],'measured_native_gate_config_sha256':gate['config_sha256'],
        'durable_output_budget':reservation,'durable_budget_sha256':sha256_file(args.durable_budget),
        'persistent_storage':storage,
        'model_loading':encoder.loading,'native_source':encoder.installed,'feature_views':list(spaces),'device':args.device,
        'numpy_version':np.__version__,'torch_version':torch.__version__,'ephemeral_output':False,
        'timing_scope':'main entry including imports/model loading/native pseudo encoding/fitting/artifacts; excludes interpreter startup and original measured-cache construction/pretraining',
        'measured_cache_encoding_seconds':encoded.get('encoding_seconds'),
        'scope':'Additional native pseudo-supervised control; no EM teacher or task-adaptive encoder training'}
    write(output/'config.json',config);metrics=[]
    def calibrate(q,y,g):
        return source_yield_calibration(q,y,1e-8) if args.dataset=='cellbench' else logratio_source_yields(q,y,g,1e-8)
    for fold_index,fold in enumerate(folds):
        folder=output/fold['name'];folder.mkdir();sample_ids=fold['sample_ids'];labels=fold['labels'];groups=fold['groups']
        measured={k:v[[index[str(i)] for i in sample_ids]] for k,v in spaces.items()};components=labels.shape[1]
        def synthesize(reference,forbidden,stem):
            counts,c,reference_ids=select_pure_references(fold['counts'],fold['pure_components'],sample_ids,reference,forbidden)
            spec={**plan['synthesis'],'seed':plan['synthesis']['seed']+fold_index};parts={k:[] for k in spaces};recipes=[]
            digest=hashlib.sha256();native_records=[];position=0
            for batch in pseudomixture_batches(counts,c,reference_ids,spec,component_count=components,batch_size=32):
                n=batch['counts'].shape[0];pseudo_ids=[fold['name']+':'+stem+':pseudo-'+str(i) for i in range(position,position+n)];position+=n
                features,record=encoder.encode(batch['counts'],fold['gene_ids'],pseudo_ids)
                if not encoder.native_gate or not encoder.native_gate.get('same_token_author_extractor_replay'):
                    raise ValueError('Generated same-token native author-extractor gate required before fitting')
                if set(features)!=set(spaces):raise ValueError('Every measured native feature view must be retained for pseudo rows')
                for name in spaces:
                    if features[name].shape!=(n,widths[name]) or not np.isfinite(features[name]).all():raise ValueError('Exact finite native pseudo feature axes required')
                    parts[name].append(features[name])
                native_records.append(record);digest.update(np.asarray(batch['counts'].toarray(),dtype='<i8').tobytes())
                recipes.append({k:v for k,v in batch.items() if k not in ('counts','target')})
            features={k:np.concatenate(v) for k,v in parts.items()}
            fields={k:np.concatenate([r[k] for r in recipes]) for k in ('read_fractions','source_reference_rows','source_reference_ids','library_totals','dirichlet_alpha')}
            np.savez_compressed(folder/(stem+'_recipes.npz'),reference_ids=reference_ids,**fields)
            np.savez_compressed(folder/(stem+'_features.npz'),**features)
            write(folder/(stem+'_synthesis.json'),{'spec':spec,'generated_count_sha256':digest.hexdigest(),
                'native_batches':native_records,'input_reference_ids':reference_ids,'feature_cache_sha256':sha256_file(folder/(stem+'_features.npz')),
                'target':'Generating read shares; method-own real training calibration converts to original nominal target'})
            return features,fields['read_fractions']
        x,q=synthesize(fold['inner_reference'],np.r_[fold['validation'],fold['query'],fold['inner_calibration']],'inner')
        cal=fold['inner_calibration'];validation=fold['validation'];choices=[]
        for view in spaces:
            models=fit_synthetic_heads(x[view],q,{**plan['head'],'seed':plan['head']['seed']+fold_index},device=args.device)
            for model in models:
                read=predict_synthetic_head(measured[view][np.r_[cal,validation]],model,device=args.device)
                gain=calibrate(read[:len(cal)],labels[cal],groups[cal]);predicted=rna_fractions_from_read_weights(read[len(cal):],gain['relative_source_yields'])
                choice={k:model[k] for k in ('width','steps','learning_rate','training_read_fraction_mse')}
                choices.append({**choice,'view':view,'validation_macro_mse':fraction_mse(predicted,labels[validation],groups[validation])})
        selected=min(choices,key=lambda r:r['validation_macro_mse'])
        per_view={v:min((c for c in choices if c['view']==v),key=lambda c:c['validation_macro_mse']) for v in spaces}
        write(folder/'selection.json',{'choices':choices,'selected':selected,'per_view_selected':per_view})
        del models,x,q
        x,q=synthesize(fold['final_reference'],np.r_[fold['query'],fold['final_calibration']],'final')
        cal=fold['final_calibration'];query=fold['query'];fixed={};gains={};primary=None
        for view,choice in per_view.items():
            final_plan={**plan['head'],'hidden_widths':[choice['width']],'learning_rates':[choice['learning_rate']],
                'steps':[choice['steps']],'seed':plan['head']['seed']+fold_index}
            model=fit_synthetic_heads(x[view],q,final_plan,device=args.device)[0];path=folder/(view+'_head.npz');np.savez_compressed(path,**model)
            values=measured[view][np.r_[cal,query]];read=predict_synthetic_head(values,model,device=args.device)
            with np.load(path,allow_pickle=False) as saved:restored={k:saved[k] for k in saved.files}
            np.testing.assert_allclose(predict_synthetic_head(values,restored,device=args.device),read,atol=1e-6,rtol=1e-6)
            gain=calibrate(read[:len(cal)],labels[cal],groups[cal]);predicted=rna_fractions_from_read_weights(read[len(cal):],gain['relative_source_yields'])
            fixed[view]=predicted;fixed[view+'_read_fractions']=read[len(cal):];gains[view]=gain
            mse=fraction_mse(predicted,labels[query],groups[query]);metrics.append({'fold':fold['name'],'model':view,'selected':choice,
                'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),'checkpoint_replay_verified':True})
            if view==selected['view']:
                np.savez_compressed(folder/'head.npz',**model);primary=(predicted,read[len(cal):],gain,mse)
        np.savez_compressed(folder/'fixed_view_predictions.npz',**fixed)
        write(folder/'fixed_view_calibrations.json',gains)
        predicted,read,gain,mse=primary
        write(folder/'calibration.json',gain);write(folder/'split.json',{k:sample_ids[fold[k]] for k in
            ('inner_reference','inner_calibration','validation','final_reference','final_calibration','query')})
        np.savez_compressed(folder/'predictions.npz',sample_ids=sample_ids[query],read_fractions=read,
            nominal_predictions=predicted,nominal_fractions=labels[query],composition_groups=groups[query])
        metrics.append({'fold':fold['name'],'model':'native-inner-selected','selected':selected,
            'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),'checkpoint_replay_verified':True})
        print('completed_native_pseudo_fold='+fold['name'],flush=True)
    if encoder.native_gate is None:raise ValueError('Generated native author-extractor gate must succeed')
    np.savez_compressed(output/'native_pseudo_author_replay.npz',**encoder.native_gate['reference_views'])
    write(output/'native_pseudo_gate.json',{k:v for k,v in encoder.native_gate.items() if k!='reference_views'})
    write(output/'metrics.json',metrics)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'eligible_folds':len(folds),'seconds':perf_counter()-started,
        'native_pseudo_author_replay_verified':True,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
        'artifacts':{p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)}
            for p in output.rglob('*') if p.is_file() and p.name!='config.json'}}
    write(output/'completed.json',done);print(json.dumps({'completed':str(output),'eligible_folds':len(folds)}),flush=True)


if __name__=='__main__':main()
