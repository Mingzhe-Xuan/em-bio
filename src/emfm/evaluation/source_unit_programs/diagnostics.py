"""Read-only classification of source and bulk failures on all fixed folds."""
from collections import Counter
from emfm.evaluation.count_supported_programs.diagnostics import fit_diagnostic,summarize_source_validation


def summarize(audits,validation_records,bulk_records):
    sources=[]
    for row in audits:
        programs=row['programs'];evidence=programs.get('source_evidence',{})
        sources.append({'geometry':row.get('geometry'), 'dataset':row.get('dataset'),
            'case_id':row.get('case_id'), 'source_fit':fit_diagnostic(programs['count']),
            'source_evidence_enabled':evidence.get('enabled',False),
            'unit':evidence.get('unit'), 'type_evidence':[
                {k:t.get(k) for k in ('estimated_genes','unestimated_genes','downweighted_genes',
                    'minimum_weight','median_weight','groups')} for t in evidence.get('types',[])]})
    counts=Counter();total=Counter();qualified=Counter()
    for row in bulk_records:
        method=row['method'];fit=row['fit'];total[method]+=1
        qualified[method]+=bool(fit.get('converged'))
        counts[method,fit.get('status','missing')]+=1
    return {'source_geometries_or_cases':len(sources),
            'source_fit_reasons':dict(Counter(r['source_fit']['reason'] for r in sources)),
            'source_diagnostics':sources,
            'source_validation':summarize_source_validation(validation_records),
            'bulk_status_counts':[{'method':m,'status':s,'cases':n} for (m,s),n in sorted(counts.items())],
            'bulk_denominators':dict(total),'bulk_qualified':dict(qualified),
            'new_fits':0,'query_method_selection':False,
            'numerical_failure_alone_is_biological_evidence':False}
