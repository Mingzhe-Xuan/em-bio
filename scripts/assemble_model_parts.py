"""Slurm-only full publisher-model validation after SFTP part transfer."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parts-directory', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--asset-manifest', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--incoming-parts', action='store_true', help='Read unadopted .bin.sftp-partial inputs; keep all full SHA gates')
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Full real model hashing and assembly requires Slurm')
    if Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        p.error('Basename run ID required')
    from emfm.data.download import sha256_file
    from emfm.data.resource_parts import assemble_checked_parts
    started = perf_counter()
    manifest = json.loads(args.asset_manifest.read_text())
    assets = manifest['assets']
    if len({a['filename'] for a in assets}) != len(assets):
        raise ValueError('Unique exact publisher assets required')
    weights = [a for a in assets if a['filename'] == 'model.safetensors']
    if len(weights) != 1:
        raise ValueError('One exact model asset required')
    for a in assets:
        if Path(a['filename']).name != a['filename']:
            raise ValueError('Safe asset filenames required')
        if a is weights[0]:
            continue
        path = args.model_dir / a['filename']
        if path.is_symlink() or path.stat().st_size != a['size'] or sha256_file(path) != a['sha256']:
            raise ValueError('All publisher metadata must be fully verified before assembly')
    output = Path('runs/resource-adoption') / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    result = {'commit': os.environ['EMFM_JOB_SOURCE_COMMIT'], 'job_id': os.environ['SLURM_JOB_ID'],
              'asset_manifest_sha256': sha256_file(args.asset_manifest), 'publisher_manifest': manifest,
              'model_dir': str(args.model_dir), 'parts_directory': str(args.parts_directory),
              'incoming_parts': args.incoming_parts,
              'scope': 'Resource integrity only; no model loading or biological inference'}
    (output / 'config.json').write_text(json.dumps(result, indent=2))
    adopted = assemble_checked_parts(args.parts_directory, args.model_dir / weights[0]['filename'], weights[0],
                                     part_suffix='.bin.sftp-partial' if args.incoming_parts else '.bin')
    result.update(model=adopted, config_sha256=sha256_file(output / 'config.json'), seconds=perf_counter()-started)
    (output / 'completed.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
