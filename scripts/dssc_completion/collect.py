"""Verify every deletion producer and export absolute-error evidence (Slurm)."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        p.error('Real aggregate construction requires immutable Slurm execution')
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root/'scripts/dssc_major'))
    from run import validate, digest, write, seal
    from emfm.evaluation.dssc_completion.reference import deletion_summary
    protocol_path = root/'configs/dssc-reference-deletion-v1.json'
    protocol = json.loads(protocol_path.read_text())
    layout = json.loads(a.layout.read_text()); expected = {(d, o) for d, r in protocol['datasets'].items() for o in r['donors']}
    if {(r['dataset'], r['omitted']) for r in layout} != expected or len(layout) != len(expected):
        raise ValueError('Complete unique deletion layout required')
    all_rows, tables, summaries, parents = [], [], {}, []
    a.output.mkdir(parents=True, exist_ok=False)
    for dataset, rule in protocol['datasets'].items():
        anchors, fitted = None, []
        for row in [r for r in layout if r['dataset'] == dataset]:
            folder = Path(row['output']); done = validate(folder)
            if (done['source_commit'] != row['source_commit'] or done['job_id'] != row['job_id']
                    or done['dataset'] != dataset or done['omitted'] != row['omitted']
                    or done['protocol_sha256'] != digest(protocol_path)
                    or done['primary_selector'] != protocol['primary_selector']
                    or done['initializations'] != protocol['initializations']):
                raise ValueError('Exact deletion source/job/design required')
            values = json.loads((folder/'anchors.json').read_text())
            if anchors is None:
                anchors = values
            elif anchors != values:
                raise ValueError('Every deletion must use byte-equivalent original anchor values')
            fitted.extend(json.loads((folder/'refits.json').read_text()))
            parents.append({'job_id': done['job_id'], 'source_commit': done['source_commit'],
                            'manifest_sha256': digest(folder/'completed.json')})
        summary = deletion_summary(anchors, fitted, rule['donors'], rule['conditions'], protocol['initializations'])
        summaries[dataset] = summary
        all_rows.extend(fitted)
        tables.extend({'dataset': dataset, 'method': 'DSSC-paper-pcc', **r} for r in summary['initialization_errors'])
    write(a.output/'summary.json', summaries); write(a.output/'predictions.json', all_rows)
    with (a.output/'absolute-reference-errors.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, delimiter='\t', fieldnames=list(tables[0]))
        writer.writeheader(); writer.writerows(tables)
    seal(a.output, {'job_id': os.environ['SLURM_JOB_ID'], 'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'],
                    'parents': parents, 'layout_sha256': digest(a.layout), 'paper_updated': False,
                    'all_predictions_complete': all(s['all_predictions_complete'] for s in summaries.values())})


if __name__ == '__main__':
    main()
