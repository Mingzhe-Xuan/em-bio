"""Refit frozen DSSC after one whole-reference identity deletion (Slurm)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['input', 'prepared', 'aggregate', 'fit-root', 'source-cache', 'rscript', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--aggregate-sha256', required=True)
    parser.add_argument('--dataset', choices=['kang', 'baron'], required=True)
    parser.add_argument('--omitted', required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual reference processing, fitting and scoring require immutable Slurm execution')
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root/'scripts/dssc_major'))
    from run import digest, write, seal, validate
    import numpy as np
    from scipy import sparse
    from emfm.evaluation.external_baselines.io import validated_bundle
    from emfm.evaluation.dssc_baseline.adapter import verified_author
    from emfm.evaluation.dssc_baseline.anchors import inference_batch
    from emfm.evaluation.dssc_major.core import prepare_arrays, select_parameters, fit_prepared
    from emfm.evaluation.dssc_major.certified import certified_pcc_search
    from emfm.evaluation.dssc_completion.reference import remove_reference
    protocol_path = root/'configs/dssc-reference-deletion-v1.json'
    protocol = json.loads(protocol_path.read_text())
    plan = json.loads((root/protocol['major_plan']).read_text())
    base = json.loads((root/plan['base_protocol']).read_text())
    rule = protocol['datasets'][args.dataset]
    if args.omitted not in rule['donors']:
        raise ValueError('One declared original identity required')
    if not 1 <= args.workers <= int(os.environ.get('SLURM_CPUS_PER_TASK', '1')):
        raise ValueError('Workers must fit the Slurm allocation')
    if digest(args.aggregate/'completed.json') != args.aggregate_sha256:
        raise ValueError('Exact original main-comparison aggregate required')
    aggregate = validate(args.aggregate)
    prepared = validate(args.prepared)
    if aggregate['prepared_manifest_sha256'] != digest(args.prepared/'completed.json'):
        raise ValueError('Exact original prepared parent required')
    if prepared['plan_sha256'] != digest(root/protocol['major_plan']):
        raise ValueError('Unchanged original main plan required')
    spec = base['input']
    status = Path('logs/job-'+spec['job_id']+'-status.json')
    if digest(status) != spec['status_sha256']:
        raise ValueError('Exact original input status receipt required')
    index, _ = validated_bundle(args.input, status,
                                spec['source'], spec['manifest_sha256'])
    items = [r for r in index if r['dataset'] == args.dataset]
    expected = {(d, c) for d in rule['donors'] for c in rule['conditions']}
    if {(r['original_case_audit']['donor'], r['original_case_audit']['condition']) for r in items} != expected:
        raise ValueError('Every original biological query and condition required')
    parents = {r['directory']: r for r in aggregate['parents']}
    author = verified_author(args.source_cache, json.loads((root/base['author_manifest']).read_text()))
    args.output.mkdir(parents=True, exist_ok=False)
    record = {'job_id': os.environ['SLURM_JOB_ID'], 'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'],
              'dataset': args.dataset, 'omitted': args.omitted, 'protocol_sha256': digest(protocol_path),
              'aggregate_manifest_sha256': args.aggregate_sha256, 'input_manifest_sha256': spec['manifest_sha256'],
              'primary_selector': protocol['primary_selector'], 'initializations': protocol['initializations'],
              'query_compositions_used_for_selection': False, 'paper_updated': False}
    write(args.output/'config.json', record)
    anchors, rows, audits = [], [], []
    for item in items:
        folder = args.input/item['directory']
        fitfolder = args.fit_root/item['directory']
        validate(fitfolder)
        if digest(fitfolder/'completed.json') != parents[item['directory']]['manifest_sha256']:
            raise ValueError('Original fit manifest changed')
        result = json.loads((fitfolder/'results.json').read_text())
        info = result['info']; audit = item['original_case_audit']
        donor, condition = audit['donor'], audit['condition']
        if item['calibration_rows'] != 0 or info['original_rows'] != 1:
            raise ValueError('Original singleton biological task without extra calibration required')
        with np.load(folder/'input.npz', allow_pickle=False) as z:
            query, types, groups = z['queries'].copy(), z['source_types'].copy(), z['source_groups'].copy()
        with np.load(folder/'evaluation.npz', allow_pickle=False) as z:
            truth = z['truth'].copy()
        if truth.shape != (1, len(item['components'])):
            raise ValueError('Original singleton type-RNA truth required')
        original = next(r for r in result['selectors'] if r['selector'] == protocol['primary_selector'])
        for initialization in protocol['initializations']:
            old = next(r for r in original['runs'] if r['initialization'] == initialization)
            with np.load(fitfolder/(protocol['primary_selector']+'-init'+str(initialization)+'-predictions.npz'), allow_pickle=False) as z:
                np.testing.assert_array_equal(z['truth'], truth)
                q = z['calibrated_full-rna'].copy()
            mse = float(np.mean((q-truth)**2))
            if abs(mse-old['fixed_budget_MSE']) > 1e-12:
                raise ValueError('Original anchor prediction replay failed')
            anchors.append({'dataset': args.dataset, 'donor': donor, 'condition': condition,
                            'initialization': initialization, 'prediction': q[0].tolist(), 'truth': truth[0].tolist(),
                            'MSE': mse, 'native_stopped': old['qualified'], 'original_fit_manifest': parents[item['directory']]['manifest_sha256']})
        if donor == args.omitted:
            continue
        header = {'dataset': args.dataset, 'omitted': args.omitted, 'donor': donor,
                  'condition': condition, 'fold': item['fold'], 'types': item['components'],
                  'query_sha256': hashlib.sha256(query.tobytes()).hexdigest()}
        try:
            source = sparse.load_npz(folder/'source-counts.npz')
            reduced, labels, remaining, detail = remove_reference(source, types, groups,
                donor=donor, allowed=audit['source_donors'], omitted=args.omitted, kinds=len(item['components']))
            batch, adaptation = inference_batch(args.dataset, query, reduced, labels, remaining,
                len(item['components']), info['seed'], base, {**audit, 'source_donors': detail['source_donors']})
            np.testing.assert_array_equal(batch[:1], query)
            out = args.output/item['directory']
            preparation = prepare_arrays(batch, reduced, labels, len(item['components']), base['preprocessing'],
                                         author, out/'prepared', info['seed'], args.rscript)
            candidates, search = certified_pcc_search(out/'prepared', author, out/'search', info['seed'], plan,
                args.rscript, selectors=(protocol['primary_selector'],), workers=args.workers)
            parameters, score = select_parameters(candidates, protocol['primary_selector'], plan)
            audits.append({**header, 'source_removal': detail, 'anchor_adaptation': adaptation,
                           'preparation': preparation, 'search': search, 'parameters': parameters, 'source_score': score})
            for initialization in protocol['initializations']:
                values, stopped, native = fit_prepared(out/'prepared', author, out/('init'+str(initialization)),
                    info['seed']+initialization, parameters, plan['final_max_iter'], plan['final_tolerance'], args.rscript)
                q = values['full-rna'][:1]
                rows.append({**header, 'initialization': initialization, 'truth': truth[0].tolist(),
                             'prediction': q[0].tolist(), 'MSE': float(np.mean((q-truth)**2)),
                             'native_stopped': bool(stopped), 'native': native})
        except (ValueError, RuntimeError, OSError, FloatingPointError, np.linalg.LinAlgError) as exc:
            present = {r['initialization'] for r in rows if r['fold'] == item['fold']}
            for initialization in protocol['initializations']:
                if initialization not in present:
                    rows.append({**header, 'initialization': initialization, 'truth': truth[0].tolist(),
                                 'prediction': None, 'MSE': None, 'native_stopped': False,
                                 'error': type(exc).__name__+': '+str(exc)})
            (args.output/(item['directory']+'-error.txt')).write_text(traceback.format_exc(), encoding='utf-8')
        write(args.output/'refits.json', rows); write(args.output/'anchors.json', anchors)
        write(args.output/'source-audits.json', audits)
        print('REFERENCE_DELETION_CASE', args.dataset, args.omitted, item['fold'], flush=True)
    write(args.output/'anchors.json', anchors)
    record.update(original_anchor_records=len(anchors), refit_records=len(rows),
                  finite_refit_records=sum(r['prediction'] is not None for r in rows))
    seal(args.output, record)


if __name__ == '__main__':
    main()
