"""Summarize fully adopted scalar platform scores; never parse biological arrays."""
import argparse
import json
from pathlib import Path
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-directory',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--bundle-metadata',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    from emfm.data.download import sha256_file
    from emfm.evaluation.platform_summary import FAMILY_MODELS,summarize_platform_scores
    metadata=json.loads(args.bundle_metadata.read_text());root=args.evidence_directory
    if args.bundle.stat().st_size!=metadata['size'] or sha256_file(args.bundle)!=metadata['sha256']:
        raise ValueError('Full adopted evidence ZIP integrity required before scalar aggregation')
    manifest=json.loads((root/'source-manifest.json').read_text());names=[r['archive'] for r in manifest]
    if len(manifest)!=metadata['records'] or len(set(names))!=len(names):raise ValueError('Full unique adopted member manifest required')
    with zipfile.ZipFile(args.bundle) as archive:
        if (json.loads(archive.read('source-manifest.json'))!=manifest
                or sorted(archive.namelist())!=sorted(names+['source-manifest.json'])):
            raise ValueError('Local adopted member list must exactly match the immutable full ZIP')
    for item in manifest:
        rel=Path(item['archive']);path=root/rel
        if rel.is_absolute() or '..' in rel.parts or '\\' in item['archive'] or path.is_symlink():
            raise ValueError('Safe complete adopted artifact paths required')
        if path.stat().st_size!=item['size'] or sha256_file(path)!=item['sha256']:
            raise ValueError('Every adopted opaque file must retain its full size/SHA')
    receipt=json.loads((root/'submission.json').read_text());rows=[];costs={};diagnostics=[]
    if receipt['source_commit']!=metadata['source_commit']:raise ValueError('Exact bundled source commit required')
    for family in FAMILY_MODELS:
        folder=root/family;config=json.loads((folder/'config.json').read_text());done=json.loads((folder/'completed.json').read_text())
        status=json.loads((folder/'job-status.json').read_text());job=receipt['jobs'][family]['job_id']
        if (status['exit_code']!=0 or status['source_commit']!=receipt['source_commit']
                or done['commit']!=receipt['source_commit'] or config['commit']!=receipt['source_commit']
                or status['job_id']!=job or config['job_id']!=job or done['job_id']!=job
                or sha256_file(folder/'config.json')!=done['config_sha256']
                or config['protocol_sha256']!=receipt['protocol_sha256']
                or done['trained_cases']!=80 or done['target_folds']!=160):
            raise ValueError('Independently successful full source family and exact provenance required')
        rows.extend(json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines())
        costs[family]={'controller_seconds':done['seconds'],'scope':'Source cache read and CPU selection/refit; native encoding/pretraining excluded'}
        if family=='classical':
            paths=list(folder.glob('count_*/fit_diagnostics.json'))
            if len(paths)!=40 or done['unique_count_reference_fits']!=40:
                raise ValueError('All40 independently cached classical reference fits required')
            for path in paths:
                diagnostics.extend(json.loads(path.read_text())['count-em'])
    if not diagnostics:raise ValueError('Complete retained classical convergence diagnostics required')
    summary=summarize_platform_scores(rows)
    summary.update(bundle_sha256=metadata['sha256'],source_commit=receipt['source_commit'],protocol_sha256=receipt['protocol_sha256'],
        controller_costs=costs,count_convergence={'raw_fits':len(diagnostics),
            'unconverged_fits':sum(not r['converged'] for r in diagnostics),
            'maximum_frank_wolfe_gap_per_read':max(r['frank_wolfe_gap_per_read'] for r in diagnostics)})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as target:target.write(json.dumps(summary,indent=2))
    print(json.dumps({'scalar_rows':summary['scalar_rows'],'output':str(args.output)}))


if __name__=='__main__':main()
