"""Training-only calibration allocation and matched quantitative readout budgets."""
import hashlib
import numpy as np


def calibration_prefix(rows, groups, sample_ids, budget, seed):
    rows=np.asarray(rows,dtype=int);groups=np.asarray(groups);ids=np.asarray(sample_ids,dtype=str)
    if (type(budget) is not int or type(seed) is not int or not 1<=budget<=len(rows)
            or len(set(rows))!=len(rows) or len(groups)!=len(ids) or len(set(ids))!=len(ids)
            or np.any(rows<0) or np.any(rows>=len(ids))):
        raise ValueError('Positive permitted budget and exact unique training rows required')
    digest=lambda text:hashlib.sha256(('calibration-budget-v1:'+str(seed)+':'+text).encode()).digest()
    names=sorted(np.unique(groups[rows]),key=lambda g:digest('group:'+str(g)))
    queues=[sorted(rows[groups[rows]==g],key=lambda r:digest('sample:'+ids[r])) for g in names]
    ordered=[queue[i] for i in range(max(map(len,queues))) for queue in queues if i<len(queue)]
    return np.asarray(ordered[:budget],dtype=int)


def calibration_composition_prefix(rows, groups, sample_ids, budget, seed):
    """Select complete recipe groups in the same metadata order as library budgets."""
    rows=np.asarray(rows,dtype=int);groups=np.asarray(groups)
    ordered=calibration_prefix(rows,groups,sample_ids,len(rows),seed)
    names=list(dict.fromkeys(groups[ordered].tolist()))
    if type(budget) is not int or not 1<=budget<=len(names):
        raise ValueError('Positive permitted composition budget required')
    return ordered[np.isin(groups[ordered],names[:budget])]


def allocation_predictions(weights, spaces, labels, fold, groups, selected, plan):
    from emfm.data.independent_task import logratio_source_yields
    from .count_mixture import rna_fractions_from_read_weights
    from .composition_readout import fit_composition_readout
    from .deconvolution_baselines import predict_ridge,predict_rbf
    selected=np.sort(np.asarray(selected,dtype=int));allowed=np.asarray(fold['training_mixture'],dtype=int)
    if not len(selected) or len(set(selected))!=len(selected) or not set(selected)<=set(allowed):
        raise ValueError('Only the allocated outer-training mixture labels may be used')
    roles={**fold,'training_mixture':selected};query=roles['evaluation'];y=np.asarray(labels)
    gain=logratio_source_yields(weights[selected],y[selected],np.asarray(groups)[selected],plan['calibration']['minimum_share'])
    predictions={'count-raw':weights[query],'count-calibrated':rna_fractions_from_read_weights(weights[query],gain['relative_source_yields'])}
    selections={};models={}
    for name,x in spaces.items():
        prediction,model,selection=fit_composition_readout(x,y,roles,groups,plan)
        predict=predict_ridge if selection['selected']['kernel']=='linear' else predict_rbf
        np.testing.assert_allclose(predict(np.asarray(x)[query],model),prediction,atol=1e-10,rtol=1e-10)
        predictions[name]=prediction;selections[name]=selection;models[name]=model
    native=min(('native-cell','native-full','native-dataset'),key=lambda k:selections[k]['selected']['validation_macro_mse'])
    predictions['native-inner-selected']=predictions[native]
    selections['native-inner-selected']={'selected_feature_space':native}
    return predictions,gain,selections,models
