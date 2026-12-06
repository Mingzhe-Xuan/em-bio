"""Slurm-only official paired immune data acquisition, raw export and audit."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import stat
import subprocess
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('configs/deconvolution-program-source-v1.json'))
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--rscript', type=Path, required=True)
    parser.add_argument('--expected-source', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('EMFM_JOB_SOURCE_COMMIT'):
        parser.error('Actual immune-reference acquisition requires Slurm')
    if args.expected_source != os.environ['EMFM_JOB_SOURCE_COMMIT']:
        raise ValueError('Exact submitted source required')
    import fcntl
    from scipy import sparse
    from emfm.data.download import curl_chunk, download_file, sha256_file
    from emfm.data.immune_program import load_kang_export
    from emfm.infrastructure.persistent_workspace import persistent_task_output
    started = perf_counter()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    if plan['transport'] not in ('direct', 'loopback_socks') or plan['range_retries'] != 0:
        raise ValueError('Explicit transport and zero automatic network retries required')
    if args.rscript.is_symlink() or not args.rscript.is_file():
        raise ValueError('Existing task-private Rscript wrapper required')
    output, storage = persistent_task_output(Path.cwd(), args.storage_root, 'deconvolution-program-inputs', args.run_id,
                                           estimated_output_bytes=512*2**20, scratch_bytes=256*2**20)
    record = {'source_commit': args.expected_source, 'job_id': os.environ['SLURM_JOB_ID'], 'protocol': plan,
              'protocol_sha256': sha256_file(args.plan), 'storage': storage, 'filters_applied': False, 'model_fitted': False}
    (output/'config.json').write_text(json.dumps(record, indent=2))
    directory = args.storage_root
    for name in ('datasets', 'deconvolution-program', 'kang18_8vs8'):
        directory = directory/name
        if not directory.exists() and not directory.is_symlink():
            directory.mkdir(mode=0o700)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('Owned private dataset components required')
    lock = directory/'.acquisition.lock'
    if lock.is_symlink():
        raise ValueError('Unlinked acquisition lock required')
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asset = plan['asset']
        if Path(asset['name']).name != asset['name']:
            raise ValueError('Literal source filename required')
        fetch = partial(curl_chunk, max_time=plan['range_timeout_seconds'], retries=0,
                        **({'direct': True} if plan['transport'] == 'direct' else {'proxy_url': 'socks5h://127.0.0.1:1080'}))
        path = download_file(asset['url'], directory/asset['name'], asset['size'], asset['sha256'],
                             expected_md5=asset['md5'], chunk_bytes=plan['chunk_bytes'], fetch=fetch,
                             progress=lambda value: print(value, flush=True))
    test_command = [str(args.rscript), '--vanilla', 'scripts/deconvolution_program_inputs/test_raw_attributes.R']
    test = subprocess.run(test_command, capture_output=True, text=True)
    (output/'r-raw-attributes-test.stdout.txt').write_text(test.stdout)
    (output/'r-raw-attributes-test.stderr.txt').write_text(test.stderr)
    (output/'r-raw-attributes-test-exit.json').write_text(json.dumps({'command': test_command, 'returncode': test.returncode}, indent=2))
    if test.returncode:
        raise RuntimeError('Tiny raw-attribute R tests failed; actual export not attempted')
    command = [str(args.rscript), '--vanilla', 'scripts/deconvolution_program_inputs/export_kang.R', str(path), str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    (output/'r-export.stdout.txt').write_text(result.stdout)
    (output/'r-export.stderr.txt').write_text(result.stderr)
    (output/'r-export-exit.json').write_text(json.dumps({'command': command, 'returncode': result.returncode}, indent=2))
    if result.returncode:
        raise RuntimeError('R raw export failed; source and logs retained')
    matrix, metadata, gene_metadata, audit = load_kang_export(output, plan)
    sparse.save_npz(output/'counts-cells-by-genes.npz', matrix)
    (output/'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    complete = {**record, 'complete': True, 'seconds': perf_counter()-started,
                'source_asset': {'path': str(path), 'sha256': asset['sha256'], 'size': asset['size']},
                'artifacts': {p.name: {'size': p.stat().st_size, 'sha256': sha256_file(p)} for p in sorted(output.iterdir()) if p.is_file()}}
    (output/'completed.json').write_text(json.dumps(complete, indent=2, allow_nan=False))
    print(json.dumps({'complete': True, 'output': str(output), 'seconds': complete['seconds'], 'cells': matrix.shape[0], 'genes': matrix.shape[1]}), flush=True)


if __name__ == '__main__':
    main()
