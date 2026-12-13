"""Complete-grid donor summaries; noise draws never increase biological N."""
import numpy as np
from emfm.evaluation.state_mixture.summary import grid_area


def initialization_summary(folds,initializations,expected):
    """Every original fold contributes; incomplete seeds are never imputed."""
    if len(folds)!=expected:raise ValueError('Complete original fold denominator required')
    rows=[]
    for seed in initializations:
        selected=[next((r for r in f if r['initialization']==seed),None) for f in folds]
        if any(sum(r['initialization']==seed for r in f)>1 for f in folds):
            raise ValueError('One final fit per initialization/fold required')
        complete=all(r is not None and np.isfinite(r['fixed_budget_MSE']) for r in selected)
        stationary=sum(r is not None and bool(r['qualified']) for r in selected)
        score=float(np.sqrt(np.mean([r['fixed_budget_MSE'] for r in selected]))) if complete else None
        rows.append({'initialization':seed,'native_budget_RMSE':score,'stationary_folds':stationary,
                     'strict_RMSE':score if complete and stationary==expected else None})
    result={'initializations':rows,'expected_folds':expected,'best_seed_selected':False,
            'variability_scope':'Final random initialization at fixed panel, CV and anchors; not biological uncertainty'}
    for field,label in [('native_budget_RMSE','native_budget'),('strict_RMSE','strict')]:
        values=[r[field] for r in rows];complete=all(v is not None for v in values)
        result[label+'_mean_RMSE']=float(np.mean(values)) if complete else None
        result[label+'_sd_RMSE']=float(np.std(values,ddof=1)) if complete and len(values)>1 else None
    return result


def state_summary(rows,donors,methods):
    strengths=[0,.25,.5,.75,1];seeds=[11,23,37,53,71]
    expected={(d,m,r,n) for d in donors for m in methods for r in strengths for n in seeds}
    records={}
    for row in rows:
        key=(row['donor'],row['method'],row['strength'],row['noise_seed'])
        if key in records:raise ValueError('Unique state rows required')
        records[key]=row
    if set(records)!=expected:raise ValueError('Every original donor/state/noise/method outcome required')
    curves=[];per_donor=[];areas=[]
    for method in methods:
        for donor in donors:
            truth=None
            for rho in strengths:
                values=[];excess=[];drift=[];stationary=0
                for noise in seeds:
                    row=records[donor,method,rho,noise];zero=records[donor,method,0,noise]
                    t=np.asarray(row['truth'],float)
                    if truth is None:truth=t
                    if not np.array_equal(truth,t):raise ValueError('Type RNA truth must remain fixed')
                    if not row.get('native_budget_output_valid',row.get('qualified',False)) or not zero.get('native_budget_output_valid',zero.get('qualified',False)):
                        raise ValueError('Incomplete original or new prediction cannot yield a subset curve')
                    q,p=np.asarray(row['prediction']),np.asarray(zero['prediction'])
                    if q.shape!=t.shape or p.shape!=t.shape or not np.isfinite([q,p,t]).all() or np.any(q<0) or np.any(p<0):
                        raise ValueError('Finite complete simplex predictions required')
                    if not all(abs(a.sum()-1)<1e-8 for a in [q,p,t]):raise ValueError('Normalized RNA shares required')
                    mse=float(np.mean((q-t)**2));mz=float(np.mean((p-t)**2))
                    if abs(mse-row['MSE'])>1e-12:raise ValueError('Saved state MSE replay failed')
                    values.append(mse);excess.append(mse-mz);drift.append(float(np.abs(q-p).sum()))
                    stationary+=int(row.get('stationarity_qualified',row.get('qualified',False)))
                per_donor.append({'method':method,'donor':donor,'strength':rho,'MSE':float(np.mean(values)),
                    'excess_MSE':float(np.mean(excess)),'L1_drift':float(np.mean(drift)),
                    'stationary_queries':stationary,'queries':5})
        for rho in strengths:
            ds=[r for r in per_donor if r['method']==method and r['strength']==rho]
            curves.append({'method':method,'strength':rho,'donors':len(ds),'queries':len(ds)*5,
                **{k:float(np.mean([r[k] for r in ds])) for k in ['MSE','excess_MSE','L1_drift']},
                'stationary_queries':sum(r['stationary_queries'] for r in ds)})
        own=[r for r in curves if r['method']==method]
        areas.append({'method':method,'donors':len(donors),'queries':len(donors)*25,
            **{k+'_area':grid_area(strengths,[r[k] for r in own]) for k in ['MSE','excess_MSE','L1_drift']},
            'stationary_queries':sum(r['stationary_queries'] for r in own)})
    return curves,areas,per_donor
