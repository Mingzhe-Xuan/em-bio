"""Complete original producer checks for later-ready statistical baselines."""
import math

METHODS=('bayesprism-full-rna','blend-emmap-full-rna')
COUNTS={'kang':16,'baron':4,'cellbench':8,'gse220605':6}


def validate_baseline(method,spec,done,folds,summary,index,input_spec):
    if (method not in METHODS or done.get('method')!=method or summary.get('method')!=method
            or done['job_id']!=spec['job_id'] or done['source_commit']!=spec['source']
            or done.get('input_source')!=input_spec['source']
            or done.get('input_manifest_sha256')!=input_spec['manifest_sha256']):
        raise ValueError('Exact previously declared baseline and original input producer required')
    expected={(r['dataset'],r['fold']) for r in index};actual=[(r['dataset'],r['fold']) for r in folds]
    if (len(index)!=34 or len(expected)!=34 or len(actual)!=34 or set(actual)!=expected
            or len(set(actual))!=34 or {d:sum(r['dataset']==d for r in index) for d in COUNTS}!=COUNTS):
        raise ValueError('Every original34 fold identity required; no successful subset')
    metrics=summary['metrics']
    if len(metrics)!=4 or {r['dataset'] for r in metrics}!=set(COUNTS):raise ValueError('All four original dataset summaries required')
    for r in metrics:
        subset=[f for f in folds if f['dataset']==r['dataset']]
        qualified=sum(f['qualified'] is True for f in subset)
        if (r['method']!=method or r['folds']!=COUNTS[r['dataset']] or r['qualified_folds']!=qualified
                or (r['RMSE'] is None)!=(qualified!=len(subset))
                or (r['RMSE'] is not None and (not math.isfinite(r['RMSE']) or r['RMSE']<0))):
            raise ValueError('Original complete denominators and failed-fold null summaries required')
    return {'complete_original_fold_traversal':True,'all34_fold_identities_verified':True,
            'qualified_folds':sum(f['qualified'] is True for f in folds),'failed_folds_retained':True,
            'new_estimator_fits_performed':False}
