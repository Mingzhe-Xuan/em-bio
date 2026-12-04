"""Install a pinned OS-matched headless R in a task-private Python venv, Slurm only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('configs/emixed-r-runtime-v1.json'))
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('R installation and checks require Slurm')
    from emfm.infrastructure.r_runtime import runtime_target, relocate_r
    from emfm.models.author_emixed import author_emixed_rna
    import numpy as np
    root = Path.cwd().resolve(); target = runtime_target(root)
    spec = json.loads(args.manifest.read_text()); started = perf_counter()
    os_release = dict(line.split('=', 1) for line in Path('/etc/os-release').read_text().splitlines() if '=' in line)
    if (os_release['ID'].strip('"'), os_release['VERSION_ID'].strip('"'), platform.machine()) != (spec['os_id'], spec['os_version'], spec['architecture']):
        raise ValueError('Exact OS/architecture mismatch')
    if shutil.disk_usage(root).free < 8 * 1024**3 + 256 * 1024**2:
        raise ValueError('Insufficient disk for private R while retaining 8 GiB floor')
    cache = root / 'cache/emixed-r-runtime'; cache.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    resources = []
    for asset in spec['packages']:
        path = cache / asset['filename']
        if not path.exists():
            errors = []
            for base in spec['base_urls']:
                incoming = path.with_suffix('.deb.partial')
                try:
                    with opener.open(base + asset['path'], timeout=45) as response, incoming.open('wb') as output:
                        shutil.copyfileobj(response, output)
                    if incoming.stat().st_size != asset['size'] or hashlib.sha256(incoming.read_bytes()).hexdigest() != asset['sha256']:
                        raise ValueError('Downloaded Debian package integrity mismatch')
                    incoming.rename(path); break
                except Exception as error:
                    errors.append(type(error).__name__ + ': ' + str(error))
            else:
                raise RuntimeError('Explicit compute-node direct package path failed: ' + repr(errors))
        if path.stat().st_size != asset['size'] or hashlib.sha256(path.read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError('Pinned Debian package integrity mismatch: ' + path.name)
        resources.append({**asset, 'verified': True})
        print('verified_package=' + path.name, flush=True)
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(target)], check=True, timeout=120)
    record = {'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'], 'job_id': os.environ['SLURM_JOB_ID'],
              'resources': resources, 'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'venv': str(target), 'python': sys.version, 'python_packages_installed': [],
              'venv_without_pip': True, 'scope': spec['scope'], 'network_mode': 'explicit-compute-direct'}
    (target / 'bootstrap.json').write_text(json.dumps(record, indent=2))
    prefix = target / 'runtime'; prefix.mkdir()
    for asset in spec['packages']:
        subprocess.run(['dpkg-deb', '-x', str(cache / asset['filename']), str(prefix)], check=True, timeout=120)
    relocation = relocate_r(target); environment = dict(os.environ)
    environment['LD_LIBRARY_PATH'] = relocation['library_path']; environment['LC_ALL'] = 'C'
    checks = {}
    for relative in ('usr/lib/R/bin/exec/R', 'usr/lib/R/lib/libR.so', 'usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3'):
        result = subprocess.run(['ldd', str(prefix / relative)], capture_output=True, text=True, check=True, env=environment, timeout=15)
        if 'not found' in result.stdout + result.stderr:
            raise ValueError('Unresolved R dependency: ' + result.stdout + result.stderr)
        checks[relative] = result.stdout
    expression = 'stopifnot(as.character(getRversion()) == "' + spec['r_version'] + '"); x<-matrix(c(2,1,1,3),2); stopifnot(max(abs(x %*% solve(x)-diag(2)))<1e-12); cat(R.version.string,"\\n"); print(extSoftVersion()); print(sessionInfo())'
    smoke = subprocess.run([relocation['rscript'], '--vanilla', '-e', expression], check=True, capture_output=True, text=True, env=environment, timeout=45)
    rng = np.random.default_rng(82); phi = rng.uniform(.1, 1, (17, 3)); phi /= phi.sum(axis=0)
    theta = np.asarray([[.1, .2, .7], [.6, .2, .2]]); sizes = np.asarray([1., 3., 7.])
    q = theta * sizes; q /= q.sum(axis=1, keepdims=True)
    native = author_emixed_rna(100000 * q @ phi.T, phi, root / 'cache/foundation-source-archives', relocation['rscript'],
                             iterations=20000, stopping=1e-14, cell_sizes=sizes)
    np.testing.assert_allclose(native['native_read_fractions'], q, atol=1e-10, rtol=0)
    np.testing.assert_allclose(native['paper_cell_size_corrected_fractions'], theta, atol=1e-10, rtol=0)
    completed = {**record, **relocation, 'ldd': checks, 'r_smoke_stdout': smoke.stdout, 'r_smoke_stderr': smoke.stderr,
                 'native_tiny_max_error': float(np.max(np.abs(native['native_read_fractions']-q))),
                 'native_source': native['source'], 'seconds': perf_counter()-started}
    (target / 'completed.json').write_text(json.dumps(completed, indent=2))
    print(json.dumps(completed), flush=True)


if __name__ == '__main__':
    main()
