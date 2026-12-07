import json
from pathlib import Path
from emfm.data.download import sha256_file


def validated_method_run(directory,status,expected_source,manifest_sha):
    root=Path(directory);d=json.loads((root/'completed.json').read_text());s=json.loads(Path(status).read_text())
    if (not d.get('complete') or s['exit_code']!=0 or d['source_commit']!=s['source_commit']
            or d['source_commit']!=expected_source or d['job_id']!=s['job_id']
            or sha256_file(root/'completed.json')!=manifest_sha):
        raise ValueError('Exact successful immutable completed producer required')
    for name,a in d['artifacts'].items():
        p=root/name
        if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink() or p.stat().st_size!=a['size'] or sha256_file(p)!=a['sha256']:
            raise ValueError('Every producer artifact SHA required')
    return d


def validated_bundle(directory,status,expected_source,manifest_sha):
    root=Path(directory);d=json.loads((root/'completed.json').read_text());s=json.loads(Path(status).read_text())
    if (not d['complete'] or s['exit_code']!=0 or d['source_commit']!=s['source_commit']
            or d['source_commit']!=expected_source or d['job_id']!=s['job_id']
            or sha256_file(root/'completed.json')!=manifest_sha):
        raise ValueError('Exact successful immutable original input bundle required')
    for name,a in d['artifacts'].items():
        p=root/name
        if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink() or p.stat().st_size!=a['size'] or sha256_file(p)!=a['sha256']:
            raise ValueError('Every original input artifact SHA required')
    config=json.loads((root/'config.json').read_text())
    if config['source_commit']!=d['source_commit'] or config['protocol_sha256']!=d['protocol_sha256']:
        raise ValueError('Exact input configuration required')
    folds=json.loads((root/'folds.json').read_text())
    counts={d:sum(r['dataset']==d for r in folds) for d in ['kang','baron','cellbench','gse220605']}
    if counts!={'kang':16,'baron':4,'cellbench':8,'gse220605':6}:raise ValueError('All original four datasets required')
    return folds,d


def author_source(name,cache,manifest=None):
    if manifest is None:manifest=Path(__file__).resolve().parents[4]/'configs/external-baseline-author-sources-v1.json'
    spec=json.loads(Path(manifest).read_text())['methods'][name];root=Path(cache)/name/spec['revision']
    for a in spec['files']:
        p=root/a['path']
        if not p.resolve().is_relative_to(root.resolve()) or p.stat().st_size!=a['size'] or sha256_file(p)!=a['sha256']:
            raise ValueError('Unmodified complete pinned author source required: '+name)
    return root,{k:spec[k] for k in ['repository','revision','source_url']}
