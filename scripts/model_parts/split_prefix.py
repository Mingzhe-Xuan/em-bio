"""Materialize canonical original316 parts from its exact preserved SFTP prefix."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'storage-root'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('manifest-sha256', 'prefix-sha256', 'expected-source', 'run-id'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--prefix-size', type=int, required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('EMFM_JOB_SOURCE_COMMIT') != a.expected_source:
        p.error('Real model prefix hashing and materialization require Slurm and exact source')
    from emfm.data.download import sha256_file
    from emfm.infrastructure.model_parts import split_verified_prefix
    from emfm.infrastructure.persistent_workspace import validated_persistent_root, persistent_task_output
    root = validated_persistent_root(Path.cwd(), a.storage_root)
    code = Path(__file__).resolve().parents[2]
    assets = code / 'configs/geneformer-v2-316m-native-assets.json'
    native = json.loads(assets.read_text())
    if native['variant'] != 'Geneformer-V2-316M':
        raise ValueError('Exact pinned original316 publisher manifest required')
    asset = next(r for r in native['assets'] if r['filename'] == 'model.safetensors')
    destination = root / 'cache/original316-canonical-parts-v1'
    prefix = root / 'cache/original316-sftp-fallback-v1/part-00000.bin.sftp-partial'
    if (a.manifest.is_symlink() or a.manifest.resolve() != destination / 'manifest.json'
            or destination.is_symlink() or prefix.is_symlink()
            or not prefix.resolve().is_relative_to(root / 'cache')
            or sha256_file(a.manifest) != a.manifest_sha256):
        raise ValueError('Exact owned immutable part plan and preserved task prefix required')
    plan = json.loads(a.manifest.read_text())
    if plan['chunk_bytes'] != 2**21:
        raise ValueError('Predeclared two-MiB canonical parts required')
    result = split_verified_prefix(prefix, destination, plan, asset, a.prefix_size, a.prefix_sha256)
    output, storage = persistent_task_output(Path.cwd(), a.storage_root, 'resource-prefix-splits', a.run_id,
                                             estimated_output_bytes=4 * 2**20)
    record = dict(source_commit=a.expected_source, job_id=os.environ['SLURM_JOB_ID'],
                  manifest_sha256=a.manifest_sha256, publisher_manifest_sha256=sha256_file(assets),
                  storage=storage, full_model_adopted=False, source_prefix_preserved=True)
    (output / 'config.json').write_text(json.dumps(record, indent=2))
    (output / 'split-prefix.json').write_text(json.dumps(result, indent=2))
    (output / 'completed.json').write_text(json.dumps({**record, 'complete': True, 'artifacts': {
        q.name: {'size': q.stat().st_size, 'sha256': sha256_file(q)}
        for q in output.iterdir() if q.is_file()}}, indent=2))
    print(json.dumps({'prefix_split_complete': True, 'full_model_adopted': False,
                      'prefix_size': result['prefix_size'], 'parts_materialized': len(result['parts'])}), flush=True)


if __name__ == '__main__':
    main()
