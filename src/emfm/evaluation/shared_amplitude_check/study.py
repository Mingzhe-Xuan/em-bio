"""Read-only direct structural diagnosis of all original held-out donors."""
import hashlib
import json
from pathlib import Path
import numpy as np
from emfm.evaluation.response_evidence.study import assemble_case, read_rows
from emfm.evaluation.program_evidence.statistics import bh_adjust
from emfm.evaluation.program_screen.evaluate import serializable
from emfm.evaluation.paired_analysis.study import write_rows
from .statistics import conditional_bootstrap, conditional_fit, response_projection, split_reproducibility


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=serializable, allow_nan=False), encoding='utf-8')


def run(parent, state_directories, settings, output):
    parent, output = Path(parent), Path(output)
    donors, types = settings['donors'], settings['types']
    cases = [r for r in json.loads((parent/'case_evidence.json').read_text())
             if r['dataset'] == 'kang' and r['condition'] == 'ctrl']
    if len(cases) != 8 or {r['donor'] for r in cases} != set(donors) or set(state_directories) != set(donors):
        raise ValueError('All eight frozen donor cases and original independent-half producers required')
    tables = {name: read_rows(parent/(name+'.tsv')) for name in
              ['heldout_gene_response', 'program_gene_mapping', 'heldout_response']}
    results, half_results, cross_rows, group_rows, audits, errors = [], [], [], [], [], []
    boot_arrays, diagnostic_arrays = {}, {}
    for donor in donors:
        case = next(r for r in cases if r['donor'] == donor)
        selected = {name: [r for r in rows if r['dataset'] == 'kang' and r['case_id'] == case['case_id']]
                    for name, rows in tables.items()}
        a, b, z, weights, _ = assemble_case(selected['heldout_gene_response'], selected['program_gene_mapping'],
                                            selected['heldout_response'], case, settings)
        directory = Path(state_directories[donor])
        audit = json.loads((directory/'input-audit.json').read_text())
        if (audit['original_case'] != case['case_id'] or audit['types'] != types
                or not audit['whole_query_donor_excluded'] or donor in audit['training_donors']
                or not audit['response_half_not_used_for_generation']):
            raise ValueError('Exact case/type axis and whole-donor-excluded frozen programs required')
        positions = {int(r['panel_position']): int(r['gene_position']) for r in selected['program_gene_mapping']}
        gene_sha = hashlib.sha256(np.asarray([positions[i] for i in range(len(z))], dtype='<i8').tobytes()).hexdigest()
        if gene_sha != audit['gene_positions_sha256']:
            raise ValueError('Independent-half gene axis does not match original frozen program panel')
        splits = audit['independent_cell_split']
        identities, seen_cells = set(), set()
        for row in splits:
            identity = row['condition'], row['type']
            left, right = set(row['response_cell_positions']), set(row['validation_cell_positions'])
            if (row['donor'] != donor or identity in identities or not row['disjoint']
                    or not left or not right or left & right or (left | right) & seen_cells
                    or len(left)+len(right) != row['original_cell_support']):
                raise ValueError('Actual original independent cells must cover each type/condition exactly once')
            identities.add(identity); seen_cells |= left | right
        if identities != {(s, k) for s in ['ctrl', 'stim'] for k in types}:
            raise ValueError('No omitted original condition/type cell split allowed')
        with np.load(directory/'generation-arrays.npz', allow_pickle=False) as arrays:
            pair = {name: arrays[name].copy() for name in
                    ['response_ctrl', 'response_stim', 'validation_ctrl', 'validation_stim']}
        if (not np.array_equal(pair['response_ctrl']+pair['validation_ctrl'], a)
                or not np.array_equal(pair['response_stim']+pair['validation_stim'], b)):
            raise ValueError('Independent cell halves must exactly reconstruct every original paired count')
        seed = int.from_bytes(hashlib.sha256((str(settings['seed'])+'|'+donor).encode()).digest()[:8], 'big')
        try:
            r = conditional_bootstrap(a, b, z, repeats=settings['bootstrap_repeats'], seed=seed)
            boot_arrays[donor] = r.pop('samples')
            results.append(dict(donor=donor, case_id=case['case_id'], **r))
            for half in ['response', 'validation']:
                h = conditional_fit(pair[half+'_ctrl'], pair[half+'_stim'], z)
                half_results.append(dict(donor=donor, half=half, **h))
            for pc in settings['descriptive_pseudocounts']:
                projections = {half: response_projection(pair[half+'_ctrl'], pair[half+'_stim'], z, weights,
                                                         pseudocount=pc)
                               for half in ['response', 'validation']}
                cross_rows.append(dict(donor=donor, pseudocount=pc, **split_reproducibility(
                    projections['response'], projections['validation'])))
                if pc == settings['pseudocount']:
                    full = response_projection(a, b, z, weights, pseudocount=pc)
                    for name, projection in [('full', full), *projections.items()]:
                        for m in range(settings['M']):
                            for k, label in enumerate(types):
                                group_rows.append(dict(donor=donor, half=name, program=m, type=label,
                                    centered_group_log2_response=float(projection['group_response'][m, k]),
                                    shared_program_log2_response=float(projection['shared'][m]),
                                    interaction_log2=float(projection['interaction'][m, k])))
                        for field in ['within', 'interaction', 'centered']:
                            diagnostic_arrays[donor+'_'+name+'_'+field] = projection[field]
            audits.append(dict(donor=donor, case_id=case['case_id'], genes=len(z),
                program_sizes=np.bincount(z).tolist(), gene_positions_sha256=gene_sha,
                raw_counts_exactly_replayed_from_two_cell_halves=True,
                frozen_control_programs=True, whole_query_donor_excluded=True,
                cells_in_two_conditions=len(seen_cells), independent_biological_donors=1,
                source_weights_fixed=True, seed=seed))
        except (ValueError, FloatingPointError) as exc:
            errors.append(dict(donor=donor, error=str(exc)))
        write_json(output/'progress.json', dict(attempted_donors=donors[:donors.index(donor)+1], failures=errors))
        print('DIRECT_STRUCTURE_DONOR', donor, flush=True)
    calibrated = [dict(donor=r['donor'], **v) for r in results if r['complete'] for v in r['calibration']]
    complete = len(results) == 8 and not errors and all(r['complete'] for r in results)
    if complete:
        if len(calibrated) != 24 or len(half_results) != 16 or len(cross_rows) != 24:
            raise ValueError('Complete predeclared donor/component/half/sensitivity design required')
        for row, q in zip(calibrated, bh_adjust([r['p_conditional_working_model'] for r in calibrated])):
            row['q_conditional_working_model_BH24'] = float(q)
    summary = dict(donors=8, qualified_donor_records=len(audits), complete=complete,
        bootstrap_repeats=settings['bootstrap_repeats'], complete_calibrations=sum(r['complete'] for r in results),
        comparison_family='8 donors x 3 nested conditional-count lack-of-fit statistics; only working-model calibration',
        failures=errors, gene_programs_refit=False, bulk_methods_compared=False,
        query_composition_labels_used=False, new_benchmark=False,
        population_inference=False, biological_unit='8 original donors; cell halves and counts are not new donors',
        smaller_p_is_lack_of_fit_not_support_for_shared_amplitude=True,
        empirical_gene_cell_dependence_not_removed=True)
    for name, data in [('donor-statistics', results), ('half-statistics', half_results),
                       ('calibration', calibrated), ('case-audit', audits), ('failure-summary', errors), ('summary', summary)]:
        write_json(output/(name+'.json'), data)
    write_rows(output/'cross-half-statistics.tsv', cross_rows)
    write_rows(output/'group-response.tsv', group_rows)
    np.savez_compressed(output/'conditional-null-statistics.npz', **boot_arrays)
    np.savez_compressed(output/'gene-diagnostics.npz', **diagnostic_arrays)
    return summary
