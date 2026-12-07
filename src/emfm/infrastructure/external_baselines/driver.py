"""Optional private native driver library selection; never changes the system."""
import json,re
from pathlib import Path
from emfm.data.download import sha256_file


def native_cuda_maps(text):
    return [line for line in text.splitlines() if line.split() and Path(line.split()[-1]).name.startswith('libcuda.so.')]


def private_driver_environment(environment,target,kernel_text,allowed_root=Path('/data/users/xmz/em-bio/environments/external-baselines-v1')):
    target=Path(target)
    if target.is_symlink() or not target.resolve().is_relative_to(Path(allowed_root).resolve()):raise ValueError('Owned task runtime only')
    record=json.loads((target/'native-driver-ready.json').read_text())
    if not record.get('cuda_matrix_test_passed') or not re.search(r'\s'+re.escape(record['kernel_driver'])+r'\s',kernel_text):
        raise ValueError('Exact unchanged kernel and successful private GPU validation required')
    library=target/'runtime/usr/lib/x86_64-linux-gnu'
    for name,a in record['libraries'].items():
        p=library/name
        if not p.resolve().is_relative_to(target.resolve()) or p.stat().st_size!=a['size'] or sha256_file(p)!=a['sha256']:
            raise ValueError('Exact private native GPU library SHA required')
    if not record['libraries']:raise ValueError('Validated native libraries required')
    answer=dict(environment);previous=answer.get('LD_LIBRARY_PATH')
    answer['LD_LIBRARY_PATH']=str(library)+((':'+previous) if previous else '')
    return answer
