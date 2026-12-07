"""Original biological cases; frozen-point witnesses precede new budget fits."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.programwise_rna import ProgramwiseRNA
from emfm.models.program_budget import ProgramBudget
from emfm.models.program_budget.readout import physical_readout
from emfm.evaluation.coherent_reference_cone.study import aggregate
from emfm.evaluation.program_screen.evaluate import serializable, write_json
from emfm.evaluation.programwise_rna.fitting import prepare_programs, compact_fit
from .fitting import fit_program_case


def frozen_witness(counts, reference, groups, fit, range_tolerance):
    old = ProgramwiseRNA(counts, reference, groups)
    weights = [np.asarray(w) for w in fit['conditional_component_weights']]
    replay = old.evaluate(weights)
    if abs(replay['negative_log_score_per_read']-fit['negative_log_score_per_read']) > 1e-9:
        raise ValueError('Original frozen likelihood must replay')
    records = []
    for b, w in zip(old.blocks, weights):
        if not b['observed_fraction']:
            continue
        h = np.repeat(np.eye(old.types), old.templates, axis=1)
        audit = physical_readout(b['reference'], w, counts[b['gene_mask']], h, range_tolerance=range_tolerance)
        records.append({'group': b['group'], 'observed_fraction': b['observed_fraction'], 'audit': audit})
    return {'blocks': records, 'new_fits': 0, 'original_likelihood_replayed': True,
            'maximum_single_block_RNA_witness_difference': max((b['observed_fraction']*b['audit']['maximum_accepted_witness_difference'] for b in records), default=0.)}


def run_budget_study(cases, plan, output, *, parent_profile_fits, parent_coherent_fits, parent_program_fits):
    output = Path(output); started = perf_counter(); rows = []; calls = 0; witnesses = []; replays = []; nesting = []; transfers = []
    keys = {(c['dataset'], c['case_id']) for c in cases}
    if len(cases) != plan['expected_pools'] or len(keys) != len(cases):
        raise ValueError('All original unique biological cases required')
    for d, rule in plan['datasets'].items():
        selected = [c for c in cases if c['dataset'] == d]
        if len(selected) != rule['expected_pools'] or len({c['donor'] for c in selected}) != rule['expected_donors']:
            raise ValueError('Original donor units required')
    arrays = {}
    with gzip.open(output/'fit-traces.jsonl.gz', 'xt', encoding='utf-8') as trace, gzip.open(output/'frozen-witnesses.jsonl.gz', 'xt', encoding='utf-8') as witness_file, (output/'predictions.jsonl').open('x') as pred:
        for i, case in enumerate(cases):
            identity = {k: case[k] for k in ['dataset', 'case_id', 'donor', 'condition', 'types']}
            r = case['reference']; before = perf_counter()
            parts, audit = prepare_programs(r, plan, case['dataset']+'|'+case['case_id'])
            preparation = perf_counter()-before
            arrays['case'+str(i)+'_reference'] = r
            for name, g in parts.items(): arrays['case'+str(i)+'_'+name] = g
            np.savez_compressed(output/'program-references.npz', **arrays)
            old = parent_program_fits[case['dataset'], case['case_id'], 'rna_type4']['fit']
            witness = frozen_witness(case['observed'], r, parts['type'], old, plan['readout_range_tolerance'])
            witness_file.write(json.dumps({**identity, 'witness': witness}, default=serializable, allow_nan=False)+'\n'); witness_file.flush()
            witnesses.append({**identity, 'maximum_single_block_RNA_witness_difference': witness['maximum_single_block_RNA_witness_difference']})
            available = {m: parent_profile_fits[case['dataset'], case['case_id'], m] for m in plan['profile_controls']}
            available.update({m: parent_coherent_fits[case['dataset'], case['case_id'], m] for m in plan['coherent_controls']})
            available.update({m: parent_program_fits[case['dataset'], case['case_id'], m] for m in plan['program_controls']})
            raw = available['raw_free']['fit']
            replays.append(np.allclose(raw['weights'], case['parent_free_fit']['weights'], atol=plan['parent_fraction_replay_tolerance'], rtol=0))
            for method in plan['new_methods']:
                before = perf_counter()
                try:
                    fit = fit_program_case(case['observed'], r, method, parts, plan)
                    if fit.get('likelihood_converged'):
                        nesting.append(fit['negative_log_score_per_read'] <= raw['negative_log_score_per_read']+2e-6)
                        if 'random' not in method:
                            nesting.append(old['negative_log_score_per_read'] <= fit['negative_log_score_per_read']+2e-6)
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    fit = {'converged': False, 'status': 'fit_exception', 'error': type(exc).__name__+': '+str(exc)}
                elapsed = perf_counter()-before; calls += 1
                available[method] = {'fit': compact_fit(fit), 'attempt_wall_seconds': elapsed+preparation}
                trace.write(json.dumps({**identity, 'method': method, **available[method]}, default=serializable, allow_nan=False)+'\n'); trace.flush()
                print(json.dumps({'case': case['case_id'], 'method': method, 'status': fit['status'], 'seconds': elapsed}), flush=True)
            for method in plan['methods']:
                record = available[method]; fit = record['fit']; prediction = fit.get('weights')
                row = {**identity, 'method': method, 'prediction': prediction, 'UMI_source_truth': case['truth'],
                       'MSE': float(np.mean((np.asarray(prediction)-case['truth'])**2)) if prediction is not None else None,
                       'converged': bool(fit['converged']), 'status': fit['status'], 'attempt_wall_seconds': record['attempt_wall_seconds'],
                       'query_truth_used_for_inference': False}
                rows.append(row); pred.write(json.dumps(row, default=serializable, allow_nan=False)+'\n'); pred.flush()
            # Query type labels enter only this post-fit mechanism audit.
            if 'held_out_type_RNA_counts' in case:
                typed = np.asarray(case['held_out_type_RNA_counts'], float)
                if not np.array_equal(typed.sum(axis=1), case['observed']):
                    raise ValueError('Posthoc labelled RNA must replay original observed pool')
                fractions = np.stack([typed[parts['type']==m].sum(axis=0) for m in range(plan['program_groups'])])/typed.sum(axis=0)
                source = ProgramBudget(case['observed'], r, parts['type'])
                outside = np.maximum(source.lower-fractions, 0)+np.maximum(fractions-source.upper, 0)
                transfers.append({**identity, 'observed_type_program_RNA_fractions': fractions,
                                  'source_lower': source.lower, 'source_upper': source.upper,
                                  'outside_entries': int(np.sum(outside>1e-10)), 'total_entries': int(outside.size),
                                  'maximum_violation': float(outside.max()), 'post_fit_only': True,
                                  'used_for_selection': False})
            write_json(output/'progress.json', {'completed_cases': i+1, 'new_fit_calls': calls})
    summary = {'metrics': [v for d in plan['datasets'] for v in aggregate(rows, plan['methods'], d)],
               'frozen_witnesses': witnesses, 'new_fit_calls': calls, 'prediction_rows': len(rows),
               'all_original_control_replays': all(replays), 'all_nested_likelihood_checks': all(nesting),
               'nested_likelihood_checks': len(nesting), 'seconds': perf_counter()-started,
               'posthoc_budget_transfer': transfers,
               'all_original_cases_retained': True, 'no_new_benchmark': True, 'novel_algorithm_claim': False}
    write_json(output/'summary.json', summary)
    write_json(output/'cases.json', [{k:c[k] for k in ['dataset','case_id','donor','condition','types','truth','genes']} for c in cases])
    if not all(replays) or not all(nesting):
        raise RuntimeError('Original control or nested-family check failed; all attempts retained')
    return summary
