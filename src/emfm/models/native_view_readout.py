"""Select a native representation and regression head using training folds only."""
from time import perf_counter

import numpy as np

from .deconvolution_baselines import fit_ridge_path,predict_ridge,fit_rbf_path,predict_rbf,fraction_mse


def fit_native_views(views,labels,groups,inner_splits,final,query,alphas,bandwidths):
    y=np.asarray(labels,dtype=float);groups=np.asarray(groups)
    final=np.asarray(final,dtype=int);query=np.asarray(query,dtype=int)
    splits=[(np.asarray(train,dtype=int),np.asarray(validation,dtype=int)) for train,validation in inner_splits]
    if (not views or not splits or y.ndim!=2 or groups.shape!=(len(y),)
            or not len(final) or not len(query) or len(set(final))!=len(final) or len(set(query))!=len(query)
            or min(np.r_[final,query])<0 or max(np.r_[final,query])>=len(y) or set(final)&set(query)):
        raise ValueError('Complete disjoint final and outer rows and nonempty native views required')
    for train,validation in splits:
        if (not len(train) or not len(validation) or len(set(train))!=len(train) or len(set(validation))!=len(validation)
                or set(train)&set(validation) or not (set(train)|set(validation))<=set(final)):
            raise ValueError('Inner training/validation must be disjoint and confined to final training rows')
    if not np.isfinite(y[final]).all():raise ValueError('Finite training targets required')
    predictions={};models={};selections={};seconds={}
    for name,values in views.items():
        started=perf_counter();x=np.asarray(values,dtype=float)
        if x.ndim!=2 or x.shape[0]!=len(y) or x.shape[1]<1 or not np.isfinite(x).all():
            raise ValueError('Complete finite native feature rows required')
        scores={};order=[]
        for train,validation in splits:
            for kernel in ('linear','rbf'):
                candidates=(fit_ridge_path(x[train],y[train],alphas) if kernel=='linear'
                    else fit_rbf_path(x[train],y[train],alphas,bandwidths))
                predict=predict_ridge if kernel=='linear' else predict_rbf
                for model in candidates:
                    key=(kernel,model['alpha'],model.get('bandwidth'))
                    if key not in scores:scores[key]=[];order.append(key)
                    scores[key].append(fraction_mse(predict(x[validation],model),y[validation],groups[validation]))
        choices=[{'kernel':key[0],'alpha':key[1],'bandwidth':key[2],
                  'validation_macro_mse':float(np.mean(scores[key])),'inner_splits':len(splits)} for key in order]
        chosen=min(choices,key=lambda row:row['validation_macro_mse'])
        if chosen['kernel']=='linear':
            model=fit_ridge_path(x[final],y[final],[chosen['alpha']])[0];predict=predict_ridge
        else:
            model=fit_rbf_path(x[final],y[final],[chosen['alpha']],[chosen['bandwidth']])[0];predict=predict_rbf
        predictions[name]=predict(x[query],model);models[name]=model
        selections[name]={'selected':chosen,'choices':choices};seconds[name]=perf_counter()-started
    selected=min(views,key=lambda name:selections[name]['selected']['validation_macro_mse'])
    predictions['native-inner-selected']=predictions[selected]
    selections['native-inner-selected']={'selected_feature_space':selected,
        'selected':selections[selected]['selected']}
    seconds['native-inner-selected']=sum(seconds.values())
    return predictions,models,selections,seconds
