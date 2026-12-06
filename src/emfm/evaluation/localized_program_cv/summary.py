"""Keep frozen donor/error gates; descriptive choices never select by truth."""
from collections import Counter
from emfm.evaluation.program_profile.study import summarize as fixed_gates


def summarize(rows,plan):
    result=fixed_gates(rows,plan)
    result['selected_candidates']=[{'dataset':dataset,'method':method,'counts':dict(Counter(r.get('selected_candidate') for r in rows if r['dataset']==dataset and r['method']==method))}
        for dataset in plan['datasets'] for method in ['localized_cv','localized_in_sample','random_localized_cv','random_localized_in_sample']]
    return result
