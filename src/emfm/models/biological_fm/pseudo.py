"""Original native pseudomixture/MLP control with source-only biological roles."""
from pathlib import Path
import hashlib,json
import numpy as np
from emfm.data.biological_fm.cache import validate_task
from emfm.data.pseudomixture import select_pure_references,pseudomixture_batches
from emfm.models.synthetic_readout import fit_synthetic_heads,predict_synthetic_head
from emfm.models.deconvolution_baselines import fraction_mse


def check_budget(plan):
    synthesis={'samples':1024,'pure_per_component':16,'dirichlet_alphas':[.2,1.,5.],
               'seed':0,'minimum_references_per_component':2}
    head={'hidden_widths':[128,512],'learning_rates':[.001],'steps':[100,500,2000],
          'batch_size':128,'weight_decay':.0001,'gradient_clip':1.,'seed':0}
    if (any(plan.get('synthesis',{}).get(k)!=v for k,v in synthesis.items())
            or any(plan.get('head',{}).get(k)!=v for k,v in head.items())):
        raise ValueError('Unchanged original1024 native pseudomixture andMLP budgets required')
    return plan


def synthesize(encoder,counts,task,views,rows,forbidden,spec,folder,stem):
    ids=task['sample_ids'];k=task['labels'].shape[1]
    source,components,source_ids=select_pure_references(counts,task['pure_components'],ids,rows,forbidden)
    parts={name:[] for name in views};recipes=[];records=[];digest=hashlib.sha256();position=0
    for batch in pseudomixture_batches(source,components,source_ids,spec,component_count=k,batch_size=32):
        n=batch['counts'].shape[0];pseudo_ids=[folder.name+':'+stem+':pseudo-'+str(i) for i in range(position,position+n)];position+=n
        features,_,audit=encoder.encode(batch['counts'],task['gene_ids'],pseudo_ids)
        gate=audit.get('native_loader_gate',{})
        if not gate.get('independent_author_loader_replay') or not gate.get('same_tokens'):
            raise ValueError('Actual independent native author-loader replay required before pseudo-head fitting')
        if set(features)!=set(views):raise ValueError('All original measured and pseudo native views required')
        for name in views:
            if features[name].shape!=(n,views[name].shape[1]) or not np.isfinite(features[name]).all():
                raise ValueError('Exact finite measured/pseudo native feature axes required')
            parts[name].append(features[name])
        recipes.append({name:batch[name] for name in ['read_fractions','source_reference_rows','source_reference_ids','library_totals','dirichlet_alpha']})
        digest.update(np.asarray(batch['counts'].toarray(),dtype='<i8').tobytes());records.append(audit)
    if position!=spec['samples']:raise ValueError('Complete original fixed pseudo-sample budget required')
    features={name:np.concatenate(value) for name,value in parts.items()}
    fields={name:np.concatenate([r[name] for r in recipes]) for name in recipes[0]}
    np.savez_compressed(folder/(stem+'_recipes.npz'),reference_ids=source_ids,**fields)
    np.savez_compressed(folder/(stem+'_features.npz'),**features)
    (folder/(stem+'_synthesis.json')).write_text(json.dumps({'spec':spec,'generated_count_sha256':digest.hexdigest(),
        'source_reference_ids':source_ids.tolist(),'native_batches':records,
        'target':'Generating selected-panel RNA/read shares; no additional mixed/cell calibration labels'},indent=2))
    return features,fields['read_fractions']


def fit_pseudo_case(encoder,counts,task,views,plan,folder,case_index,*,device='cuda'):
    validate_task(task);folder=Path(folder)
    if (not folder.is_dir() or type(case_index) is not int or case_index<0 or counts.shape!=(len(task['sample_ids']),len(task['gene_ids']))
            or not views or any(v.ndim!=2 or len(v)!=len(task['sample_ids']) or not np.isfinite(v).all() for v in views.values())):
        raise ValueError('Exact complete original biological counts, measured views and source roles required')
    spec={**plan['synthesis'],'seed':plan['synthesis']['seed']+case_index}
    head_plan={**plan['head'],'seed':plan['head']['seed']+case_index}
    inner=task['inner_training'];validation=task['inner_validation'];final=task['final_training'];query=task['evaluation']
    generated,targets=synthesize(encoder,counts,task,views,inner,np.r_[validation,query],spec,folder,'inner')
    choices=[]
    for view in views:
        models=fit_synthetic_heads(generated[view],targets,head_plan,device=device)
        for model in models:
            predicted=predict_synthetic_head(views[view][validation],model,device=device)
            choices.append({**{k:model[k] for k in ['width','steps','learning_rate','training_read_fraction_mse']},
                'view':view,'validation_macro_mse':fraction_mse(predicted,task['labels'][validation],task['groups'][validation])})
    selected=min(choices,key=lambda r:r['validation_macro_mse'])
    per_view={view:min((r for r in choices if r['view']==view),key=lambda r:r['validation_macro_mse']) for view in views}
    selection={'choices':choices,'selected':selected,'per_view_selected':per_view}
    (folder/'selection.json').write_text(json.dumps(selection,indent=2))
    del models,generated,targets
    generated,targets=synthesize(encoder,counts,task,views,final,query,spec,folder,'final')
    predictions={}
    for view,choice in per_view.items():
        final_plan={**head_plan,'hidden_widths':[choice['width']],'learning_rates':[choice['learning_rate']],'steps':[choice['steps']]}
        model=fit_synthetic_heads(generated[view],targets,final_plan,device=device)[0]
        path=folder/(view+'_head.npz');np.savez_compressed(path,**model)
        values=views[view][query];predicted=predict_synthetic_head(values,model,device=device)
        with np.load(path,allow_pickle=False) as z:restored={k:z[k] for k in z.files}
        np.testing.assert_allclose(predict_synthetic_head(values,restored,device=device),predicted,atol=1e-6,rtol=1e-6)
        predictions[view]=predicted
    predictions['native-inner-selected']=predictions[selected['view']]
    np.savez_compressed(folder/'predictions.npz',**predictions,sample_ids=task['sample_ids'][query])
    (folder/'split.json').write_text(json.dumps({k:task['sample_ids'][task[k]].tolist()
        for k in ['inner_training','inner_validation','final_training','evaluation']},indent=2))
    return selection,{'checkpoint_replay_verified':True,'evaluation_truth_loaded':False,'real_mixture_training_labels':0,
                      'actual_pseudo_samples_per_phase':spec['samples'],'native_views':list(views),
                      'candidate_checkpoints':len(choices),'calibration':'Identity: source-panel RNA/read target; zero real mixed labels'}
