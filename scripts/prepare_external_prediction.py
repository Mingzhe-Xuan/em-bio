"""Build nested external dose payloads after source, native cache and policy validation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort-dir', type=Path, required=True)
    parser.add_argument('--embedding-dir', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--outer-dose', type=float, required=True)
    parser.add_argument('--validation-dose', type=float, required=True)
    parser.add_argument('--min-cells-per-replicate', type=int, required=True)
    parser.add_argument('--min-replicates', type=int, required=True)
    parser.add_argument('--gene-policy', choices=('all-human', 'native-vocabulary'), required=True)
    parser.add_argument('--genes', type=int, default=1000)
    parser.add_argument('--dimensions', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cells-per-condition-replicate', type=int)
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real external prediction preparation requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run-id must be a directory basename')
    if min(args.min_cells_per_replicate, args.min_replicates, args.genes, args.dimensions) < 1:
        parser.error('Explicit positive eligibility and representation budgets required')
    if args.cells_per_condition_replicate is not None and args.cells_per_condition_replicate < args.min_cells_per_replicate:
        parser.error('Cell budget must be at least the eligibility threshold')
    if (args.outer_dose not in (10, 100, 1000, 10000) or args.validation_dose not in (10, 100, 1000, 10000)
            or args.outer_dose == args.validation_dose):
        parser.error('Distinct measured positive outer and validation doses required')
    import numpy as np
    from emfm.data.download import sha256_file
    from emfm.data.external_cohort import load_prepared_cohort
    from emfm.data.external_prediction import load_native_cohort_cache, external_nested_fold, validate_external_protocol

    started = time.perf_counter()
    commit = os.environ.get('EMFM_JOB_SOURCE_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    protocol = None
    if args.protocol is not None:
        protocol = json.loads(args.protocol.read_text())
        validate_external_protocol(protocol, vars(args))
    counts, all_genes, records, cohort_config, cohort_done = load_prepared_cohort(args.cohort_dir)
    if protocol is not None and (protocol['cohort_config_sha256'] != cohort_done['config_sha256']
            or protocol['count_audit_sha256'] != cohort_done['artifacts']['audit.json']['sha256']):
        raise ValueError('Cohort differs from the frozen external protocol')
    embeddings, input_mask, encoder_config, loading, encoder_done = load_native_cohort_cache(
        args.embedding_dir, records, all_genes, cohort_done, args.gene_policy)
    counts = counts[:, input_mask]
    genes = {key: value[input_mask] for key, value in all_genes.items()}
    if np.any(np.asarray(counts.sum(axis=1)).ravel() <= 0):
        raise ValueError('Requested shared input support leaves empty libraries')
    output = Path('runs/prediction-data') / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(schema_version=1, commit=commit, job_id=os.environ['SLURM_JOB_ID'],
        doses=[args.outer_dose], expected_width=2058, data_sha256=cohort_done['matrix_observed_sha256'],
        cohort_config_sha256=cohort_done['config_sha256'],
        embedding_sha256=encoder_done['artifacts']['embeddings.npz']['sha256'],
        embedding_config_sha256=encoder_done['config_sha256'],
        embedding_repository=loading['repository'], embedding_revision=loading['revision'],
        embedding_input_representation=encoder_config['input_representation'],
        scope='Exploratory external whole-dose payloads; no query embeddings exported; no predictions yet')
    if protocol is not None:
        config.update(protocol_sha256=sha256_file(args.protocol), selection_metric=protocol['selection_metric'])
    splits, eligibility, tasks, artifacts = [], [], [], {}
    settings = cohort_config['configuration']
    for catalog in settings['catalog_numbers']:
        for line in settings['cell_lines']:
            payloads, audit = external_nested_fold(counts, embeddings, genes, records, catalog, line,
                args.outer_dose, args.validation_dose, min_cells_per_replicate=args.min_cells_per_replicate,
                min_replicates=args.min_replicates, genes_budget=args.genes, dimensions=args.dimensions, seed=args.seed,
                cells_per_condition_replicate=args.cells_per_condition_replicate)
            eligibility.append(audit)
            if not audit['eligible']:
                continue
            task = audit['task_id']; tasks.append(task)
            folder = output / f'{task}_{args.outer_dose:g}'; folder.mkdir()
            for stage, (training, evaluation) in payloads.items():
                for label, values in [('train', training), ('evaluation', evaluation)]:
                    path = folder / f'{stage}_{label}.npz'; np.savez_compressed(path, **values)
                    artifacts[str(path.relative_to(output))] = {'size': path.stat().st_size, 'sha256': sha256_file(path)}
                splits.append({'drug': task, 'outer_dose': args.outer_dose, 'stage': stage,
                    'catalog_number': catalog, 'cell_line': line, 'dose_unit': 'nM', 'time_h': 24,
                    'train_cells': len(training['genes']), 'evaluation_cells': len(evaluation['genes']),
                    'genes': training['genes'].shape[1]})
    config['drugs'] = tasks
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    (output / 'eligibility.json').write_text(json.dumps(eligibility, indent=2))
    if protocol is not None and set(tasks) != set(protocol['expected_eligible_tasks']):
        raise ValueError('Observed eligible tasks differ from frozen cohort count audit')
    if not tasks:
        raise ValueError('No eligible external cases; exclusion audit retained without successful completion')
    artifacts['eligibility.json'] = {'size': (output/'eligibility.json').stat().st_size,
                                     'sha256': sha256_file(output/'eligibility.json')}
    done = {'schema_version': 1, 'commit': commit, 'job_id': os.environ['SLURM_JOB_ID'],
            'config_sha256': sha256_file(output/'config.json'), 'artifacts': artifacts,
            'splits': splits, 'eligible_tasks': len(tasks), 'excluded_tasks': len(eligibility) - len(tasks),
            'seconds': time.perf_counter() - started, 'scope': config['scope']}
    (output/'completed.json').write_text(json.dumps(done, indent=2))
    print(json.dumps(done), flush=True)


if __name__ == '__main__':
    main()
