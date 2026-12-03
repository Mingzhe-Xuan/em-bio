"""Join original annotations to a completed matrix and restore source identity/hash QC."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix-audit', type=Path, required=True)
    parser.add_argument('--sources-record', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real original-annotation recovery requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run-id must be a directory basename')
    import h5py
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.h5ad_audit import _values
    from emfm.data.sciplex2 import _decode
    from emfm.data.sciplex3 import (read_original_rows, read_hash_map, read_drug_map,
                                   recover_original_identity, harmonized_conflicts)

    started = time.perf_counter()
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    manifest_bytes = Path('configs/sciplex3-source-assets.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    sources = json.loads(args.sources_record.read_text())
    source_job = json.loads(Path(f"logs/job-{sources['job_id']}-status.json").read_text())
    if (source_job['exit_code'] != 0 or source_job['source_commit'] != sources['commit']
            or sources['manifest_sha256'] != hashlib.sha256(manifest_bytes).hexdigest()
            or sources['output'] != 'data/sciplex3/sources'):
        raise ValueError('Exact source acquisition and independent successful exit required')
    source_dir = Path(sources['output'])
    recorded = {x['filename']: x for x in sources['assets']}
    if set(recorded) != {x['filename'] for x in manifest['assets']}:
        raise ValueError('Exact complete original-source asset set required')
    for asset in manifest['assets']:
        path = source_dir / asset['filename']
        if (recorded[asset['filename']]['observed_reference_sha256'] != asset['observed_reference_sha256']
                or path.stat().st_size != asset['size']
                or sha256_file(path) != asset['observed_reference_sha256']):
            raise ValueError('Original source reference bytes differ')
    matrix_audit = json.loads(args.matrix_audit.read_text())
    matrix_job = json.loads(Path(f"logs/job-{matrix_audit['job_id']}-status.json").read_text())
    if (matrix_audit['dataset'] != 'sciplex3_13350497' or matrix_job['exit_code'] != 0
            or matrix_job['source_commit'] != matrix_audit['commit']):
        raise ValueError('Completed fixed matrix audit and independent successful exit required')
    matrix_path = Path('data/external-validation/sciplex3_13350497/SrivatsanTrapnell2020_sciplex3.h5ad')
    if sha256_file(matrix_path) != matrix_audit['observed_sha256']:
        raise ValueError('Matrix bytes changed after the integrity audit')
    with h5py.File(matrix_path, 'r') as handle:
        obs = handle['obs']
        ids = _values(obs, _decode(obs.attrs.get('_index', '_index')))
        fields = ('perturbation', 'dose_value', 'time', 'cell_line', 'replicate', 'well', 'plate')
        columns = {field: _values(obs, field) for field in fields if field in obs}
    if len(ids) != matrix_audit['shape'][0] or len(set(ids)) != len(ids):
        raise ValueError('Matrix observation index differs from completed audit')
    if any(len(values) != len(ids) for values in columns.values()):
        raise ValueError('Matrix observation columns differ in length')
    lookup = {str(value): i for i, value in enumerate(ids)}
    hash_map = read_hash_map(source_dir / 'sciChem3_screen2_hashMeta_data.tsv')
    drug_map = read_drug_map(source_dir / 'drugProperties_short.tsv')
    output = Path('runs/validation-metadata') / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    seen, matched = set(), np.zeros(len(ids), dtype=bool)
    counts, rejections, conflicts, groups = Counter(), Counter(), Counter(), Counter()
    units = set()
    with gzip.open(output / 'cohort_24h.jsonl.gz', 'wt', encoding='utf-8') as cohort:
        for row in read_original_rows(source_dir / 'GSM4150378_sciPlex3_pData.txt.gz'):
            counts['original_rows'] += 1
            cell = row['cell']
            if cell in seen:
                raise ValueError('Duplicate original cell ID')
            seen.add(cell)
            index = lookup.get(cell)
            if index is None:
                counts['original_rows_absent_from_matrix'] += 1
                continue
            matched[index] = True
            counts['matched_matrix_cells'] += 1
            identity = recover_original_identity(row, hash_map, drug_map)
            rejections.update(identity['identity_reasons'] + identity['hash_qc_reasons'])
            if identity['identity_verified']:
                counts['original_identity_verified'] += 1
                disagreements = harmonized_conflicts(identity, {k: v[index] for k, v in columns.items()})
                conflicts.update(disagreements)
                if disagreements:
                    counts['identity_verified_but_harmonized_conflict'] += 1
                elif identity['hash_qc_pass']:
                    counts['identity_hash_qc_and_harmonization_pass'] += 1
                    group = tuple(identity[k] for k in ('cell_line', 'drug', 'catalog_number',
                                                       'dose_encoded', 'time', 'replicate'))
                    groups[group] += 1
                    units.add(identity['culture_unit'])
                    if identity['eligible_24h']:
                        counts['eligible_24h_before_rna_qc'] += 1
                        cohort.write(json.dumps({'h5ad_row': int(index), **identity}, allow_nan=False) + '\n')
            if counts['matched_matrix_cells'] % 100000 == 0:
                print(json.dumps(dict(counts)), flush=True)
    if not matched.all():
        raise ValueError(f'Original pData lacks {int((~matched).sum())} matrix cell IDs')
    keys = ('cell_line', 'drug', 'catalog_number', 'dose_encoded', 'time', 'replicate')
    audit = {'counts': dict(counts), 'original_rejection_reasons': dict(rejections),
             'harmonized_conflict_fields': dict(conflicts), 'harmonized_columns_missing': sorted(set(fields) - set(columns)),
             'hash_map_pairs': len(hash_map), 'drug_catalog_entries': len(drug_map),
             'source_culture_units_not_proof_of_independent_biological_replicates': len(units),
             'condition_counts_after_identity_and_hash_qc': [dict(zip(keys, key), cells=n) for key, n in sorted(groups.items())],
             'dose_unit': 'nM', 'physical_dose_unit_verified': True,
             'unit_source': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/',
             'scope': 'Exact cell-ID join, author hash QC and harmonized label consistency; no RNA QC, model fitting or independent replicate proof'}
    (output / 'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    completed = {'commit': commit, 'job_id': os.environ['SLURM_JOB_ID'],
                 'sources_job_id': sources['job_id'], 'matrix_audit_job_id': matrix_audit['job_id'],
                 'source_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                 'matrix_observed_sha256': matrix_audit['observed_sha256'],
                 'counts': dict(counts), 'cohort_observed_sha256': sha256_file(output / 'cohort_24h.jsonl.gz'),
                 'seconds': time.perf_counter() - started, 'scope': audit['scope']}
    (output / 'completed.json').write_text(json.dumps(completed, indent=2))
    print(json.dumps(completed), flush=True)


if __name__ == '__main__':
    main()
