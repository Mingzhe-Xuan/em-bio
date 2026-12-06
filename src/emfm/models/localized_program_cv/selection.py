"""Fixed proper-score selection, with failed fits separate from infinite loss."""
import numpy as np


def select_model(catalogue,scores,*,folds=2,tolerance=1e-8):
    eligible=[c['name'] for c in catalogue if c['eligible']];metrics=[];fit_complete=True;denominators=[]
    if len(set(c['name'] for c in catalogue))!=len(catalogue) or not np.isfinite(tolerance) or tolerance<0:raise ValueError('Unique candidate identities and nonnegative numerical tolerance required')
    for name in eligible:
        rows=[r for r in scores if r['candidate']==name]
        if len(rows)!=folds or sorted(r['fold'] for r in rows)!=list(range(folds)):raise ValueError('Exactly one score per held-out fold and candidate required')
        complete=all(r['fit_converged'] for r in rows);fit_complete &= complete
        count=sum(r['validation_counts'] for r in rows);denominators.append(count)
        finite=complete and count>0 and all(r['loss_sum'] is not None for r in rows)
        metrics.append({'candidate':name,'all_training_fits_converged':complete,'validation_counts':count,
            'loss_per_count':sum(r['loss_sum'] for r in rows)/count if finite else None,
            'infinite_proper_loss':any(r['score_status']=='infinite_proper_loss' for r in rows)})
    if not eligible or len(set(denominators))!=1:raise ValueError('Common complete gene/count validation denominators required')
    finite=[m for m in metrics if m['loss_per_count'] is not None]
    if not fit_complete or not finite:return {'converged':False,'status':'incomplete_training_fits_or_no_finite_model','selected':None,'metrics':metrics}
    best=min(m['loss_per_count'] for m in finite)
    selected=next(m['candidate'] for m in metrics if m['loss_per_count'] is not None and m['loss_per_count']<=best+tolerance)
    return {'converged':True,'status':'all_training_fits_certified','selected':selected,'metrics':metrics,
        'selection_uses_proportion_truth':False,'selection_tolerance_per_count':tolerance,'gene_heldout_not_biological_replication':True}
