"""Resolve a complete diagnostic replay without accepting a partial baseline."""
import json
from pathlib import Path
from emfm.data.download import sha256_file
from .io import validated_method_run


def complete_blade_replay(directory, status, index, *, job_id, source, input_manifest):
    """Freeze a completed parent's hash and preserve all original error records."""
    directory=Path(directory);status=Path(status)
    terminal=json.loads(status.read_text(encoding='utf-8'))
    if (str(terminal.get('job_id'))!=str(job_id) or terminal.get('source_commit')!=source
            or terminal.get('exit_code')!=0):
        raise ValueError('The exact successful replay job and source must be terminal')
    manifest=sha256_file(directory/'completed.json')
    parent=validated_method_run(directory,status,source,manifest)
    if (str(parent['job_id'])!=str(job_id) or parent.get('method')!='blade'
            or parent.get('input_manifest_sha256')!=input_manifest
            or parent.get('exception_tracebacks_requested') is not True):
        raise ValueError('Exact BLADE diagnostic replay and original input manifest required')
    expected=[(r['dataset'],r['fold']) for r in index]
    counts={d:sum(r['dataset']==d for r in index) for d in ['kang','baron','cellbench','gse220605']}
    if counts!={'kang':16,'baron':4,'cellbench':8,'gse220605':6} or len(set(expected))!=34:
        raise ValueError('All 34 unique original input folds are required')
    rows=json.loads((directory/'folds.json').read_text(encoding='utf-8'))
    if [(r['dataset'],r['fold']) for r in rows]!=expected:
        raise ValueError('Every original fold must remain in its original order')
    traces=[]
    for item,row in zip(index,rows):
        if row.get('method')!='blade' or type(row.get('qualified')) is not bool:
            raise ValueError('Original BLADE qualification records required')
        if not row['qualified'] and row.get('MSE') is not None:
            raise ValueError('An unqualified fold must retain its null score')
        if 'error' in row:
            name=item['directory']+'-error.txt'
            if (row['qualified'] or row.get('error_traceback_file')!=name
                    or name not in parent['artifacts']
                    or 'Traceback (most recent call last)' not in (directory/name).read_text(encoding='utf-8')):
                raise ValueError('Each exception must preserve its full original traceback artifact')
            traces.append(name)
    return dict(job_id=str(job_id),source_commit=source,manifest_sha256=manifest,
                status_sha256=sha256_file(status),original_folds=34,
                exception_traceback_files=traces,all_parent_artifacts_verified=True,
                no_refit=True,successful_subset_used=False)
