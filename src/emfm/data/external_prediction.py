"""Verified native cache and whole-dose external prediction payloads."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from emfm.data.download import sha256_file
from emfm.data.prediction_task import make_prediction_payload


def validate_external_protocol(protocol, arguments):
    if (protocol['schema_version'] != 1
            or protocol['selection_metric'] not in ('pooled', 'replicate-macro')
            or any(arguments.get(k) != value for k, value in protocol['preparation'].items())
            or [arguments['outer_dose'], arguments['validation_dose']] not in protocol['holdout_pairs']):
        raise ValueError('Preparation differs from the frozen external protocol')


def load_native_cohort_cache(directory, records, genes, cohort_done, gene_policy):
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text())
    done = json.loads((directory / 'completed.json').read_text())
    loading = json.loads((directory / 'loading.json').read_text())
    status = json.loads(Path(f"logs/job-{done['job_id']}-status.json").read_text())
    if (config['schema_version'] != 1 or done['schema_version'] != 1
            or config['commit'] != done['commit'] or config['job_id'] != done['job_id']
            or status['exit_code'] != 0 or status['source_commit'] != done['commit']
            or done['partial_integration_only'] or config['max_cells'] is not None
            or config['cohort_config_sha256'] != cohort_done['config_sha256']
            or config['data_sha256'] != cohort_done['matrix_observed_sha256']
            or config['cohort_commit'] != cohort_done['commit']
            or config['gene_policy'] != gene_policy or done['input_gene_policy'] != gene_policy
            or config['input_representation'] != 'log1p'
            or done['input_format']['representation'] != 'log1p'
            or done['input_format']['library_normalization_applied']
            or not done['input_format']['native_log_branch_supported']
            or loading['repository'] != 'arcinstitute/SE-600M'
            or loading['revision'] != '5a9a80f44f7ce32ce57059933ef0d735d7c10ce5'
            or not loading['strict_state_dict_loaded']
            or sha256_file(directory / 'config.json') != done['config_sha256']
            or sha256_file(directory / 'loading.json') != done['loading_sha256']):
        raise ValueError('Complete native cache, explicit input policy and matched source/independent exit required')
    if set(done['artifacts']) != {'embeddings.npz', 'vocabulary.npz'}:
        raise ValueError('Exact native cache artifact set required')
    for name, artifact in done['artifacts'].items():
        path = directory / name
        if path.stat().st_size != artifact['size'] or sha256_file(path) != artifact['sha256']:
            raise ValueError('Native cache artifact integrity failed: ' + name)
    with np.load(directory / 'embeddings.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    with np.load(directory / 'vocabulary.npz', allow_pickle=False) as archive:
        vocab = {k: archive[k] for k in archive.files}
    n, p = len(records), len(genes['symbols'])
    if (arrays['embeddings'].shape != (n, 2058) or not np.isfinite(arrays['embeddings']).all()
            or done['cells'] != n or done['source_cohort_cells'] != n or done['embedding_dimensions'] != 2058
            or not np.array_equal(arrays['original_row_indices'], [r['h5ad_row'] for r in records])
            or not np.array_equal(arrays['cell_ids'], [r['cell_id'] for r in records])
            or not np.array_equal(vocab['source_symbols'], genes['symbols'])
            or any(vocab[k].shape != (p,) or vocab[k].dtype != np.bool_ for k in ('input_mask', 'mapped_mask'))):
        raise ValueError('Native cache cell/gene alignment failed')
    expected = np.ones(p, dtype=bool) if gene_policy == 'all-human' else vocab['mapped_mask']
    if (gene_policy not in ('all-human', 'native-vocabulary') or not expected.any()
            or not np.array_equal(vocab['input_mask'], expected)
            or not np.array_equal(vocab['mapped_original_var_indices'], genes['original_var_indices'][vocab['mapped_mask']])):
        raise ValueError('Actual encoder input vocabulary mask differs')
    return arrays['embeddings'], expected, config, loading, done


def external_nested_fold(counts, embeddings, genes, records, catalog, line, outer_dose, validation_dose,
                         *, min_cells_per_replicate, min_replicates, genes_budget=1000, dimensions=10, seed=0,
                         cells_per_condition_replicate=None):
    """One catalog/line case; eligibility uses labels/counts before any prediction."""
    from emfm.data.prediction_task import validate_task_ids

    task = f'{catalog}_{line}'
    validate_task_ids([task])
    measured = (0, 10, 100, 1000, 10000)
    if (outer_dose not in measured[1:] or validation_dose not in measured[1:] or outer_dose == validation_dose
            or min_cells_per_replicate < 1 or min_replicates < 1 or catalog == 'S0000'):
        raise ValueError('Distinct measured holdouts and explicit positive eligibility thresholds required')
    if (cells_per_condition_replicate is not None
            and (not isinstance(cells_per_condition_replicate, int)
                 or cells_per_condition_replicate < min_cells_per_replicate)):
        raise ValueError('Cell budget must be an integer at least the eligibility threshold')
    selected = [i for i, r in enumerate(records) if r['cell_line'] == line
                and r['catalog_number'] in (catalog, 'S0000')]
    units = Counter((records[i]['dose_encoded'], records[i]['replicate']) for i in selected)
    reasons = []
    for dose in measured:
        eligible = [rep for (d, rep), n in units.items() if d == dose and n >= min_cells_per_replicate]
        if len(eligible) < min_replicates:
            reasons.append({'dose_nM': dose, 'eligible_replicates': len(eligible)})
    audit = {'task_id': task, 'catalog_number': catalog, 'cell_line': line, 'time_h': 24, 'dose_unit': 'nM',
             'outer_dose': outer_dose, 'validation_dose': validation_dose,
             'cells_per_condition_replicate': cells_per_condition_replicate,
             'counts_by_dose_replicate': [{'dose_nM': d, 'replicate': r, 'cells': n}
                                         for (d, r), n in sorted(units.items())],
             'eligible': not reasons, 'ineligible_conditions': reasons}
    if reasons:
        return {}, audit
    view = [dict(r, source_drug=r['drug'], drug=task) for r in records]
    lookup = {i: i for i in selected}
    outer = [i for i in selected if records[i]['dose_encoded'] != outer_dose]
    test = [i for i in selected if records[i]['dose_encoded'] == outer_dose]
    inner = [i for i in outer if records[i]['dose_encoded'] != validation_dose]
    validation = [i for i in outer if records[i]['dose_encoded'] == validation_dose]

    def budget(rows):
        if cells_per_condition_replicate is None:
            return rows
        groups = {}
        for i in rows:
            r = records[i]; groups.setdefault((r['dose_encoded'], r['replicate']), []).append(i)
        chosen = []
        for group in groups.values():
            ordered = sorted(group, key=lambda i: hashlib.sha256(
                f"{seed}|{records[i]['cell_id']}".encode('utf-8')).digest())
            chosen.extend(ordered[:cells_per_condition_replicate])
        return sorted(chosen)

    payloads = {}
    for stage, train_rows, query_rows in [('inner', inner, validation), ('outer', outer, test)]:
        train_rows = budget(train_rows)
        if stage == 'inner':
            query_rows = budget(query_rows)
        train, query = make_prediction_payload(counts, embeddings, lookup, view, train_rows, query_rows,
            genes=genes_budget, dimensions=dimensions, seed=seed)
        train['feature_symbols'] = genes['symbols'][train['feature_indices']]
        train['original_var_indices'] = genes['original_var_indices'][train['feature_indices']]
        for values, rows in [(train, train_rows), (query, query_rows)]:
            values['cohort_rows'] = np.asarray(rows, dtype=np.int64)
            values['original_rows'] = np.asarray([records[i]['h5ad_row'] for i in rows], dtype=np.int64)
            for target, field in [('replicate_ids', 'replicate'), ('culture_units', 'culture_unit'),
                                  ('source_catalog_numbers', 'catalog_number')]:
                values[target] = np.asarray([records[i][field] for i in rows], dtype=str)
        payloads[stage] = (train, query)
    return payloads, audit
