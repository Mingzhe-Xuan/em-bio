"""Primary forward prediction; reverse predictions cannot rescue failed gates."""
import numpy as np


def summarize(rows,sources,plan):
    metrics=[];gates=[]
    for pc in plan['source_pseudocounts']:
        for direction in ['forward','reverse']:
            group=[r for r in rows if r['pseudocount']==pc and r['direction']==direction];scores={}
            for method in plan['methods']:
                selected=[r for r in group if r['method']==method];donors={}
                for donor in sorted({r['donor'] for r in selected}):
                    current=[r for r in selected if r['donor']==donor];valid=[r for r in current if r['valid']]
                    donors[donor]={'rows':len(current),'valid_rows':len(valid),'nll_per_read':float(np.mean([r['nll_per_read'] for r in valid])) if len(current)==len(valid) else None,
                        'KL_per_read':float(np.mean([r['KL_per_read'] for r in valid])) if len(current)==len(valid) else None}
                complete=len(donors)==plan['expected_donors'] and all(v['nll_per_read'] is not None for v in donors.values());scores[method]=donors
                metrics.append({'pseudocount':pc,'direction':direction,'primary':direction=='forward','method':method,'rows':len(selected),'valid_rows':sum(r['valid'] for r in selected),
                    'mean_donor_nll_per_read':float(np.mean([v['nll_per_read'] for v in donors.values()])) if complete else None,
                    'mean_donor_KL_per_read':float(np.mean([v['KL_per_read'] for v in donors.values()])) if complete else None,'donors':donors})
            wins={};deltas={}
            for control in plan['controls']:
                deltas[control]={d:scores['paired_half'][d]['nll_per_read']-v['nll_per_read'] for d,v in scores[control].items() if d in scores['paired_half'] and scores['paired_half'][d]['nll_per_read'] is not None and v['nll_per_read'] is not None}
                wins[control]=sum(v<0 for v in deltas[control].values())
            source=[v for v in sources if v['pseudocount']==pc]
            coverage=len(group)==plan['expected_rows_per_pseudocount_direction'] and all(r['valid'] for r in group)
            eligible=len(source)==plan['expected_donors'] and all(v['eligible'] for v in source)
            gate={'pseudocount':pc,'direction':direction,'primary':direction=='forward','full_coverage':coverage,'all_source_eligible':eligible,
                'improved_donors_vs_controls':wins,'paired_minus_control_donor_nll':deltas,
                'passes_capacity_gate':bool(coverage and eligible and all(len(deltas[c])==plan['expected_donors'] and wins[c]>=plan['required_improved_donors'] for c in plan['controls']))}
            gates.append(gate)
    return {'metrics':metrics,'capacity_gates':gates,'all_primary_capacity_gates_pass':all(g['passes_capacity_gate'] for g in gates if g['primary']),
            'reverse_is_secondary':True,'bulk_deconvolution_accuracy_claim':False}
