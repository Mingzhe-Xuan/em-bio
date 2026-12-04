"""Nested whole-composition linear/RBF adaptation with a fixed final label budget."""
import numpy as np
from emfm.data.independent_task import nested_composition_roles
from .deconvolution_baselines import fit_ridge_path,predict_ridge,fit_rbf_path,predict_rbf,fraction_mse


def fit_composition_readout(features, labels, fold, groups, plan):
    x,y=np.asarray(features,dtype=float),np.asarray(labels,dtype=float)
    inner=nested_composition_roles(fold,groups);scores={};order=[]
    if not inner:raise ValueError('At least two training compositions required for nested selection')
    for group,train,validation in inner:
        for kernel in ('linear','rbf'):
            models=(fit_ridge_path(x[train],y[train],plan['ridge_alphas']) if kernel=='linear' else
                    fit_rbf_path(x[train],y[train],plan['ridge_alphas'],plan['rbf_bandwidths']))
            predict=predict_ridge if kernel=='linear' else predict_rbf
            for model in models:
                key=(kernel,model['alpha'],model.get('bandwidth'))
                if key not in scores:scores[key]=[];order.append(key)
                scores[key].append(fraction_mse(predict(x[validation],model),y[validation],np.asarray(groups)[validation]))
    choices=[{'kernel':k[0],'alpha':k[1],'bandwidth':k[2],'validation_macro_mse':float(np.mean(scores[k])),
              'validation_compositions':len(scores[k])} for k in order]
    chosen=min(choices,key=lambda r:r['validation_macro_mse']);final=np.concatenate([fold['reference'],fold['training_mixture']])
    if chosen['kernel']=='linear':
        model=fit_ridge_path(x[final],y[final],[chosen['alpha']])[0];predict=predict_ridge
    else:
        model=fit_rbf_path(x[final],y[final],[chosen['alpha']],[chosen['bandwidth']])[0];predict=predict_rbf
    return predict(x[fold['evaluation']],model),model,{'selected':chosen,'choices':choices,'final_rows':final.tolist()}
