"""Aggregate overlapping reference panels at actual source-donor level."""
import numpy as np


def summarize(rows,audits,plan):
    metrics=[];gates=[]
    for dataset,rule in plan['datasets'].items():
        for pseudo in plan['source_pseudocounts']:
            group=[r for r in rows if r['dataset']==dataset and r['pseudocount']==pseudo]
            source=[r for r in audits if r['dataset']==dataset and r['pseudocount']==pseudo]
            donor_scores={}
            for method in plan['methods']:
                method_rows=[r for r in group if r['method']==method];donors={}
                for donor in sorted({r['source_donor'] for r in method_rows}):
                    current=[r for r in method_rows if r['source_donor']==donor];valid=[r for r in current if r['valid']]
                    supported=[r['supported'] for r in valid if r['supported']['valid']]
                    donors[donor]={'rows':len(current),'valid_rows':len(valid),
                        'nll_per_read':float(np.mean([r['nll_per_read'] for r in valid])) if len(valid)==len(current) else None,
                        'KL_per_read':float(np.mean([r['KL_per_read'] for r in valid])) if len(valid)==len(current) else None,
                        'supported_valid_rows':len(supported),'supported_nll_per_read':float(np.mean([r['nll_per_read'] for r in supported])) if supported else None,
                        'unseen_gene_UMI_fraction':float(np.mean([r['unseen_gene_UMI_fraction'] for r in valid])) if valid else None}
                donor_scores[method]=donors;complete=len(donors)==rule['expected_donors'] and all(v['nll_per_read'] is not None for v in donors.values())
                metrics.append({'dataset':dataset,'pseudocount':pseudo,'method':method,'rows':len(method_rows),'valid_rows':sum(r['valid'] for r in method_rows),
                    'source_donors':len(donors),'mean_source_donor_nll_per_read':float(np.mean([v['nll_per_read'] for v in donors.values()])) if complete else None,
                    'mean_source_donor_KL_per_read':float(np.mean([v['KL_per_read'] for v in donors.values()])) if complete else None,'donors':donors})
            wins={};deltas={}
            for control in plan['controls']:
                delta={d:donor_scores['saturated'][d]['nll_per_read']-v['nll_per_read'] for d,v in donor_scores[control].items()
                       if d in donor_scores['saturated'] and v['nll_per_read'] is not None and donor_scores['saturated'][d]['nll_per_read'] is not None}
                deltas[control]=delta;wins[control]=sum(v<0 for v in delta.values())
            coverage=len(group)==rule['expected_rows_per_pseudocount'] and all(r['valid'] for r in group)
            converged=len(source)==rule['expected_source_fits_per_pseudocount'] and all(r['converged'] for r in source)
            gates.append({'dataset':dataset,'pseudocount':pseudo,'full_primary_coverage':coverage,'all_source_IPF_converged':converged,
                'required_improved_source_donors':rule['required_improved_donors'],'improved_source_donors':wins,'saturated_minus_control_source_donor_nll':deltas,
                'passes_repeatability_gate':bool(coverage and converged and all(len(deltas[c])==rule['expected_donors'] and wins[c]>=rule['required_improved_donors'] for c in plan['controls']))})
    return {'metrics':metrics,'repeatability_gates':gates,'all_repeatability_gates_pass':all(g['passes_repeatability_gate'] for g in gates)}
