"""Slurm-only full artifact audit, score replay and strong-reference figures."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage-root', type=Path, required=True)
    for name in ['expected-source', 'run-id']:
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    if (not os.environ.get('SLURM_JOB_ID')
            or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != args.expected_source):
        parser.error('Actual strong-reference aggregation and figures require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.evaluation.external_baselines.io import validated_method_run
    from emfm.evaluation.reference_uncertainty.collection import read_score_rows
    from emfm.evaluation.reference_uncertainty.strong_collection import validated_effects, plot_effects
    from emfm.evaluation.paired_analysis.study import write_json
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    code = Path(__file__).resolve().parents[2]
    plan_path = code/'configs/deconvolution-reference-uncertainty-strong-blend-v1.json'
    roster_path = code/'configs/deconvolution-reference-uncertainty-strong-blend-producers-v1.json'
    plan, roster = json.loads(plan_path.read_text()), json.loads(roster_path.read_text())
    base_path = code/plan['base_plan']
    if sha256_file(base_path) != plan['base_plan_sha256']:
        raise ValueError('Unchanged original donor design required')
    base = json.loads(base_path.read_text())
    if list(roster) != ['kang', 'baron'] or set(roster) != set(base['datasets']):
        raise ValueError('Both original strong-reference cohort producers required')
    root = validated_persistent_root(Path.cwd(), args.storage_root)
    accepted, parents = {}, {}
    for dataset, spec in roster.items():
        label = spec['run_id']
        if Path(label).name != label or label in ['.', '..'] or not spec['job_id'].isdecimal():
            raise ValueError('Exact literal owned producer identity required')
        folder = root/'runs/deconvolution-reference-uncertainty-strong-blend'/label
        status = Path.cwd()/'logs'/('job-'+spec['job_id']+'-status.json')
        if (folder.is_symlink() or status.is_symlink()
                or not folder.resolve().is_relative_to(root/'runs/deconvolution-reference-uncertainty-strong-blend')
                or not status.resolve().is_relative_to(Path.cwd()/'logs')):
            raise ValueError('Owned immutable producer paths required')
        manifest = folder/'completed.json'
        if manifest.is_symlink():
            raise ValueError('Ordinary immutable producer manifests required')
        digest = sha256_file(manifest)
        done = validated_method_run(folder, status, spec['source'], digest)
        if (done['job_id'] != spec['job_id'] or done['dataset'] != dataset
                or done['protocol_sha256'] != sha256_file(plan_path)
                or done['both_fixed_query_and_whole_cohort_estimands'] is not True
                or done['original_main_replaced'] is not False
                or not json.loads((folder/'anchor-replay.json').read_text())['complete']):
            raise ValueError('Exact successful strong-reference producer and anchor replay required')
        summary = json.loads((folder/'summary.json').read_text())
        if summary['dataset'] != dataset:
            raise ValueError('Exact original cohort required')
        result = validated_effects(summary, read_score_rows(folder/'anchor-query-scores.tsv'),
                                  read_score_rows(folder/'query-scores.tsv'), base['datasets'][dataset])
        for filename, estimand in [('fixed-query-reference-effects.json', 'fixed_original_queries'),
                                   ('whole-cohort-deletion-effects.json', 'whole_cohort_deletion')]:
            declared = json.loads((folder/filename).read_text())
            expected = {m: e[estimand] for m, e in result['effects'].items()}
            if declared != expected:
                raise ValueError('Every complete saved deletion effect must replay from query rows')
        accepted[dataset] = result
        parents[dataset] = dict(**spec, manifest_sha256=digest, status_sha256=sha256_file(status),
                               all_artifacts_verified=True)
    output, storage = persistent_task_output(Path.cwd(), root,
        'deconvolution-reference-uncertainty-strong-blend-summary', args.run_id,
        estimated_output_bytes=16*2**20)
    config = dict(source_commit=args.expected_source, job_id=os.environ['SLURM_JOB_ID'],
        protocol_sha256=sha256_file(plan_path), roster_sha256=sha256_file(roster_path),
        parents=parents, storage=storage, no_refits=True,
        both_original_estimands_replayed=True, population_confidence_interval=False)
    write_json(output/'config.json', config)
    write_json(output/'summary.json', dict(datasets=accepted, all_parent_artifacts_verified=True,
                                          no_new_population_p_values_or_intervals=True))
    plot_effects(accepted, output)
    write_json(output/'completed.json', {**config, 'complete': True,
        'artifacts': {p.name: dict(size=p.stat().st_size, sha256=sha256_file(p))
                      for p in output.iterdir() if p.is_file()}})
    print(json.dumps(dict(output=str(output), datasets=list(accepted))), flush=True)


if __name__ == '__main__':
    main()
