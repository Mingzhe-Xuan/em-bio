"""Complete-denominator summaries for the declared DSSC readouts."""
import numpy as np


def summarize_readouts(rows, expected):
    keys = [(r['dataset'], r['directory']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate original fold evidence')
    result = []
    for dataset, count in expected.items():
        selected = [r for r in rows if r['dataset'] == dataset]
        if len(selected) != count:
            raise ValueError('All original fold outcomes required')
        good = [r for r in selected if r['qualified']]
        scores = {}
        for readout in ['full-rna', 'author-p', 'selected-rna']:
            scores[readout] = {
                name: float(np.sqrt(np.mean([r['readouts'][readout][name] for r in good])))
                if len(good) == count else None
                for name in ['calibrated_MSE', 'uncalibrated_MSE']}
        result.append({'dataset': dataset, 'folds': count, 'qualified_folds': len(good),
                       'RMSE': scores['full-rna']['calibrated_MSE'], 'readouts_RMSE': scores})
    return result
