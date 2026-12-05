"""Full original8/6-fold additional raw-expression pseudo-supervised control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter


def write(path,value):path.write_text(json.dumps(value,indent=2,default=lambda x:x.tolist()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=('cellbench','gse220605'),required=True)
    parser.add_argument('--protocol',type=Path,default=Path('configs/pseudomixture-readout-v1.json'))
    parser.add_argument('--run-id',required=True);parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--shared-memory-output',action='store_true')
    parser.add_argument('--durable-budget',type=Path);args=parser.parse_args()
    if args.shared_memory_output and args.durable_budget:parser.error('Choose exactly one output reservation mode')
    if not os.environ.get('SLURM_JOB_ID'):parser.error('Real pseudo generation/fitting requires Slurm')
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):parser.error('Safe basename run ID required')
    import numpy as np
    import torch
    from emfm.data.download import sha256_file
    from emfm.data.pseudomixture_task import load_pseudomixture_task
    from emfm.data.pseudomixture import select_pure_references,pseudomixture_batches
    from emfm.data.independent_task import logratio_source_yields
    from emfm.models.deconvolution_baselines import log_library_counts,source_yield_calibration,fraction_mse
    from emfm.models.synthetic_readout import fit_synthetic_heads,predict_synthetic_head
    from emfm.models.count_mixture import rna_fractions_from_read_weights
    if args.device=='cuda' and torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    started=perf_counter();plan=json.loads(args.protocol.read_text());folds,source=load_pseudomixture_task(args.dataset)
    if plan['schema_version']!=1 or args.dataset not in plan['datasets']:raise ValueError('Fixed complete synthetic-control protocol required')
    bound=sum(4*(f['counts'].shape[1]+1)*max(plan['head']['hidden_widths'])+16*f['counts'].shape[1]+4*1024**2 for f in folds)
    budget=None
    if args.shared_memory_output:
        from emfm.infrastructure.audit_workspace import shared_task_output
        output=shared_task_output(Path.cwd(),args.run_id,'pseudo-readout',minimum_free_bytes=max(128*1024**2,2*bound+128*1024**2))
    else:
        if args.durable_budget:
            from emfm.data.resource_budget import bounded_output_reservation
            budget=bounded_output_reservation(json.loads(args.durable_budget.read_text()),'pseudomixture-control',bound,shutil.disk_usage('.').free)
        elif shutil.disk_usage('.').free<8*1024**3+2*bound:raise RuntimeError('Persistent experiment output reserve not met')
        output=Path('runs/pseudomixture-control')/args.run_id
    output.mkdir(parents=True,exist_ok=False)
    config={'commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],'job_id':os.environ['SLURM_JOB_ID'],'dataset':args.dataset,
        'family':'raw-expression','protocol':plan,'protocol_sha256':sha256_file(args.protocol),'source':source,
        'device':args.device,'numpy_version':np.__version__,'torch_version':torch.__version__,
        'output_directory':str(output.resolve()),'ephemeral_output':args.shared_memory_output,
        'durable_output_budget':budget,'durable_budget_sha256':sha256_file(args.durable_budget) if args.durable_budget else None,
        'scope':'Additional raw pseudo-supervised control; native pseudo adaptation not yet compared'}
    write(output/'config.json',config);metrics=[]
    def calibrate(q,y,g):
        return (source_yield_calibration(q,y,1e-8) if args.dataset=='cellbench' else logratio_source_yields(q,y,g,1e-8))
    for index,fold in enumerate(folds):
        folder=output/fold['name'];folder.mkdir();ids=fold['sample_ids'];labels=fold['labels'];groups=fold['groups']
        values=log_library_counts(fold['counts']);components=labels.shape[1]
        def synthesize(reference,forbidden,stem):
            x,c,reference_ids=select_pure_references(fold['counts'],fold['pure_components'],ids,reference,forbidden)
            spec={**plan['synthesis'],'seed':plan['synthesis']['seed']+index};parts=[];recipes=[];digest=hashlib.sha256()
            for batch in pseudomixture_batches(x,c,reference_ids,spec,component_count=components,batch_size=32):
                digest.update(np.asarray(batch['counts'].toarray(),dtype='<i8').tobytes())
                parts.append(log_library_counts(batch['counts']));recipes.append({k:v for k,v in batch.items() if k!='counts'})
            fields={key:np.concatenate([r[key] for r in recipes]) for key in
                ('read_fractions','source_reference_rows','source_reference_ids','library_totals','dirichlet_alpha')}
            np.savez_compressed(folder/(stem+'_recipes.npz'),reference_ids=reference_ids,**fields)
            write(folder/(stem+'_synthesis.json'),{'spec':spec,'generated_count_sha256':digest.hexdigest(),
                'input_reference_ids':reference_ids,'target':'Generating read fractions, not nominal RNA/cell fractions'})
            return np.concatenate(parts),fields['read_fractions']
        x,q=synthesize(fold['inner_reference'],np.r_[fold['validation'],fold['query'],fold['inner_calibration']],'inner')
        models=fit_synthetic_heads(x,q,{**plan['head'],'seed':plan['head']['seed']+index},device=args.device);choices=[]
        cal=fold['inner_calibration'];validation=fold['validation']
        for model in models:
            read=predict_synthetic_head(values[np.r_[cal,validation]],model,device=args.device)
            gain=calibrate(read[:len(cal)],labels[cal],groups[cal])
            predicted=rna_fractions_from_read_weights(read[len(cal):],gain['relative_source_yields'])
            choices.append({k:model[k] for k in ('width','steps','learning_rate','training_read_fraction_mse')})
            choices[-1]['validation_macro_mse']=fraction_mse(predicted,labels[validation],groups[validation])
        selected=min(choices,key=lambda r:r['validation_macro_mse']);write(folder/'selection.json',{'choices':choices,'selected':selected})
        del models,x,q
        x,q=synthesize(fold['final_reference'],np.r_[fold['query'],fold['final_calibration']],'final')
        final_plan={**plan['head'],'hidden_widths':[selected['width']],'learning_rates':[selected['learning_rate']],
            'steps':[selected['steps']],'seed':plan['head']['seed']+index}
        model=fit_synthetic_heads(x,q,final_plan,device=args.device)[0];np.savez_compressed(folder/'head.npz',**model)
        cal=fold['final_calibration'];query=fold['query'];read=predict_synthetic_head(values[np.r_[cal,query]],model,device=args.device)
        with np.load(folder/'head.npz',allow_pickle=False) as saved:restored={k:saved[k] for k in saved.files}
        replay=predict_synthetic_head(values[np.r_[cal,query]],restored,device=args.device)
        np.testing.assert_allclose(replay,read,atol=1e-6,rtol=1e-6)
        gain=calibrate(read[:len(cal)],labels[cal],groups[cal]);predicted=rna_fractions_from_read_weights(read[len(cal):],gain['relative_source_yields'])
        write(folder/'calibration.json',gain)
        write(folder/'split.json',{key:ids[fold[key]] for key in
            ('inner_reference','inner_calibration','validation','final_reference','final_calibration','query')})
        np.savez_compressed(folder/'predictions.npz',sample_ids=ids[query],read_fractions=read[len(cal):],
            nominal_predictions=predicted,nominal_fractions=labels[query],composition_groups=groups[query])
        mse=fraction_mse(predicted,labels[query],groups[query]);metrics.append({'fold':fold['name'],
            'nominal_fraction_macro_mse':mse,'nominal_fraction_macro_rmse':float(np.sqrt(mse)),
            'checkpoint_replay_verified':True,'selected':selected})
        print('completed_pseudo_fold='+fold['name'],flush=True)
    write(output/'metrics.json',metrics)
    done={**config,'config_sha256':sha256_file(output/'config.json'),'eligible_folds':len(folds),'seconds':perf_counter()-started,
        'artifacts':{p.relative_to(output).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)}
            for p in output.rglob('*') if p.is_file() and p.name!='config.json'}}
    write(output/'completed.json',done);print(json.dumps({'completed':str(output),'eligible_folds':len(folds)}),flush=True)


if __name__=='__main__':main()
