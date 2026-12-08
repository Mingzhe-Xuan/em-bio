"""Replay original biological axes before optional post-fit interpretation."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from emfm.evaluation.count_supported_programs.inputs import source_reference
from emfm.evaluation.paired_analysis.study import write_json, write_rows
from emfm.models.program_profile import ProgramProfile
from .statistics import (partition, source_log_response, heldout_response,
                         unique_symbol_mapping, expression_strata, enrichment, adjust_family)


def aggregate_sources(matrix, metadata, fields, case, training_donors):
    """The held-out donor is excluded across every condition, not only this query."""
    if case['donor'] in training_donors or len(set(training_donors)) != len(training_donors):
        raise ValueError('Unique original training donors must exclude the whole query donor')
    if matrix.shape[0] != len(metadata):
        raise ValueError('Original metadata/count row axis required')
    donors, conditions, labels = [metadata[fields[k]].astype(str).to_numpy() for k in ('donor', 'condition', 'type')]
    genes = np.asarray(case['genes'], int)
    if (len(np.unique(genes)) != len(genes) or not len(genes)
            or np.any(genes < 0) or np.any(genes >= matrix.shape[1])):
        raise ValueError('Exact original unique panel positions required')
    def summed(donor, condition, label):
        index = np.flatnonzero((donors == donor) & (conditions == condition) & (labels == label))
        if not len(index):
            raise ValueError('Missing observed donor/condition/type support')
        return np.asarray(matrix[index][:, genes].sum(axis=0)).ravel()
    source = [np.column_stack([summed(d, case['condition'], label) for d in training_donors])
              for label in case['types']]
    query = np.column_stack([summed(case['donor'], case['condition'], label) for label in case['types']])
    return source, query, summed


def describe_case(case, arrays, prefix, count_audit, fit, dataset, settings, databases):
    matrix, metadata = dataset['counts'], dataset['metadata']
    training = [d for d in dataset['donors'] if d != case['donor']]
    source, query, summed = aggregate_sources(matrix, metadata, dataset['fields'], case, training)
    reference, _ = source_reference(source, [dataset['pseudocount']] * len(source))
    saved_reference = arrays[prefix + '_reference']
    if reference.shape != saved_reference.shape or not np.allclose(reference, saved_reference, atol=1e-14, rtol=0):
        raise ValueError('Original full reference/source order replay failed')
    z = partition(arrays[prefix + '_count'], reference.shape[0])
    groups = len(np.unique(z))
    if groups != settings['program_groups'] or not count_audit['converged']:
        raise ValueError('Only original qualified fixed-program fits may be interpreted')
    source_rows = []
    for k, x in enumerate(source):
        exposure = x.sum(axis=0)
        if not np.array_equal(exposure, count_audit['exposures'][k]):
            raise ValueError('Actual original panel exposures/order required')
        profiles = arrays[prefix + '_source_program_type' + str(k)]
        h = source_log_response(profiles, exposure)
        for m in range(groups):
            for d, name in enumerate(training):
                source_rows.append({'program': m, 'type': case['types'][k], 'source_donor': name,
                                    'panel_RNA_exposure': float(exposure[d]),
                                    'allocation_probability': float(profiles[m, d]),
                                    'log2_relative_allocation': float(h[m, d])})
    if not fit['converged']:
        raise ValueError('Original query fit failed; no activity interpretation')
    prepared = ProgramProfile(query.sum(axis=1), reference, z)
    replay = prepared.evaluate(fit['pre_response_component_weights'])
    if (not np.allclose(replay['group_amplitudes'], fit['group_amplitudes'], atol=1e-10, rtol=0)
            or not np.allclose(replay['type_RNA_weights'], fit['weights'], atol=1e-10, rtol=0)):
        raise ValueError('Original query count/parameter/readout replay failed')
    amplitudes = [{'program': m, 'amplitude': float(a), 'zero_amplitude': bool(a == 0),
                   'log2_amplitude': float(np.log2(a)) if a > 0 else None}
                  for m, a in enumerate(replay['group_amplitudes'])]
    source_all = np.column_stack(source)
    support = source_all.sum(axis=1) > 0
    mean = (source_all / source_all.sum(axis=0)).mean(axis=1)
    detection = (source_all > 0).mean(axis=1)
    strata = expression_strata(mean, detection, bins=settings['strata_bins'])
    mappings, enrichment_rows, nulls = [], [], []
    for database, gene_sets in databases.items():
        annotated = set().union(*gene_sets.values())
        mapping = unique_symbol_mapping(dataset['symbols'], np.asarray(case['genes']), support, annotated)
        for r in mapping:
            r.update(database=database, program=int(z[r['panel_position']]),
                     mean_source_relative_RNA=float(mean[r['panel_position']]),
                     source_unit_detection=float(detection[r['panel_position']]),
                     matched_null_stratum=int(strata[r['panel_position']]))
        derived = int.from_bytes(hashlib.sha256(
            (str(settings['seed'])+'|'+case['dataset']+'|'+case['case_id']+'|'+database).encode()).digest()[:8], 'big')
        rows, audit = enrichment(z, mapping, gene_sets, strata, database=database,
                                 minimum=settings['term_minimum'], maximum=settings['term_maximum'],
                                 repeats=settings['null_repeats'], seed=derived)
        mappings.extend(mapping); enrichment_rows.extend(rows); nulls.append(audit)
    adjust_family(enrichment_rows)
    heldout, gene_response = [], []
    if case['dataset'] == 'kang' and case['condition'] == settings['paired_conditions'][0]:
        control, stimulated = [np.column_stack([summed(case['donor'], condition, label)
                               for label in case['types']]) for condition in settings['paired_conditions']]
        h = heldout_response(control, stimulated, z, pseudocount=settings['heldout_pseudocount'])
        pc = settings['heldout_pseudocount']
        normalized = [(x+pc)/(x+pc).sum(axis=0) for x in (control, stimulated)]
        gene_log = np.log2(normalized[1]/normalized[0])
        for k, label in enumerate(case['types']):
            for m in range(groups):
                heldout.append({'program': m, 'type': label, 'log2_relative_panel_response': float(h[m,k]),
                                'raw_control_program_count': float(control[z==m,k].sum()),
                                'raw_stimulated_program_count': float(stimulated[z==m,k].sum()),
                                'program_genes': int(np.sum(z==m)),
                                'gene_positive_fraction': float(np.mean(gene_log[z==m,k] > 0))})
            for g in range(len(z)):
                gene_response.append({'gene_position': int(case['genes'][g]), 'program': int(z[g]),
                                      'type': label, 'log2_relative_panel_response': float(gene_log[g,k]),
                                      'raw_control_count': float(control[g,k]),
                                      'raw_stimulated_count': float(stimulated[g,k])})
    return {'source_response': source_rows, 'query_amplitudes': amplitudes,
            'program_gene_mapping': mappings, 'enrichment_all': enrichment_rows,
            'heldout_response': heldout, 'heldout_gene_response': gene_response,
            'null_audits': nulls, 'program_sizes': np.bincount(z).tolist(),
            'whole_query_donor_excluded': True, 'reference_query_amplitudes_replayed': True,
            'paired_response_available': bool(heldout)}


def run_study(parent, datasets, databases, settings, output):
    parent, output = Path(parent), Path(output)
    cases = json.loads((parent/'cases.json').read_text())
    keys = [(r['dataset'], r['case_id']) for r in cases]
    if (len(keys) != len(set(keys)) or len(keys) != sum(settings['expected_cases'].values())
            or {d:sum(k[0]==d for k in keys) for d in settings['expected_cases']} != settings['expected_cases']):
        raise ValueError('Every original unique biological case required')
    audits = {(r['dataset'], r['case_id']):r for r in json.loads((parent/'program-audits.json').read_text())}
    fits = {}
    with gzip.open(parent/'fit-traces.jsonl.gz', 'rt') as stream:
        for line in stream:
            r = json.loads(line)
            if r['method'] == 'shared_count4':
                key = r['dataset'], r['case_id']
                if key in fits:
                    raise ValueError('Unique original query trace required')
                fits[key] = r
    if set(audits) != set(keys) or set(fits) != set(keys):
        raise ValueError('Exact complete program/fit identities required')
    tables = {name:[] for name in ['source_response','query_amplitudes','program_gene_mapping',
                                  'enrichment_all','heldout_response','heldout_gene_response']}
    summaries, failures = [], []
    with np.load(parent/'program-references.npz', allow_pickle=False) as arrays:
        for i, case in enumerate(cases):
            key = case['dataset'], case['case_id']
            identity = {k:case[k] for k in ['dataset','case_id','donor','condition']}
            for original in (audits[key], fits[key]):
                if any(original[k] != case[k] for k in ['donor','condition','types']):
                    raise ValueError('Original donor/condition/type order must match every artifact')
            try:
                result = describe_case(case, arrays, 'case'+str(i), audits[key]['programs']['count'],
                                      fits[key]['fit'], datasets[case['dataset']], settings, databases)
            except (ValueError, FloatingPointError) as exc:
                # A failed original case remains in the denominator. No subset score is produced.
                failures.append({**identity, 'reason': str(exc)})
                continue
            for name in tables:
                tables[name].extend({**identity, **r} for r in result[name])
            summaries.append({**identity, **{k:v for k,v in result.items() if k not in tables}})
            print(json.dumps({'program_evidence_case': case['case_id'], 'dataset': case['dataset']}), flush=True)
    for name, rows in tables.items():
        write_rows(output/(name+'.tsv'), rows)
    write_json(output/'case_evidence.json', summaries)
    write_json(output/'failure_summary.json', failures)
    summary = {'original_cases': len(cases), 'qualified_descriptions': len(summaries),
               'failed_descriptions': len(failures), 'expected_cases': settings['expected_cases'],
               'heldout_control_program_cases': len({(r['dataset'],r['case_id']) for r in tables['heldout_response']}),
               'family': 'within each case, all supplied databases x all programs x all size-eligible terms',
               'no_cross_fold_program_alignment': True, 'annotations_used_for_training': False,
               'new_benchmark': False, 'pathway_activation_or_causality_claim': False,
               'heldout_response_matched_null_completed': False,
               'technical_program_figures_completed': False}
    write_json(output/'summary.json', summary)
    return summary
