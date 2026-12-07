"""Strict parent pins and unchanged original source case reconstruction."""
import gzip
import json
from pathlib import Path
import numpy as np
from emfm.data.download import sha256_file


def validated_parent(path,status,pin,root):
    path,status=Path(path),Path(status)
    if path.is_symlink() or not path.resolve().is_relative_to(root/'runs'/pin['category']) or status.is_symlink():
        raise ValueError('Owned nonsymlink exact parent required')
    if sha256_file(path/'completed.json')!=pin['manifest_sha256'] or sha256_file(status)!=pin['status_sha256']:
        raise ValueError('Exact frozen parent/status hashes required')
    done=json.loads((path/'completed.json').read_text());terminal=json.loads(status.read_text())
    if (not done['complete'] or terminal['exit_code']!=0 or done['job_id']!=terminal['job_id']
            or done['source_commit']!=terminal['source_commit'] or done['source_commit']!=pin['source_commit']
            or done['protocol_sha256']!=sha256_file(Path(pin['protocol']))):
        raise ValueError('Successful original parent source and protocol required')
    for name,info in done['artifacts'].items():
        p=path/name
        if Path(name).name!=name or p.is_symlink() or p.stat().st_size!=info['size'] or sha256_file(p)!=info['sha256']:
            raise ValueError('Every original parent artifact hash required')
    return done


def load_biological_cases(args,plan,root):
    import pandas as pd
    from scipy import sparse
    from emfm.evaluation.program_screen.inputs import validated_input
    from emfm.evaluation.source_precision.inputs import prepare_precision_cases
    original=json.loads(Path(plan['original_count_protocol']).read_text())
    if args.raw_input.is_symlink() or not args.raw_input.resolve().is_relative_to(root/'runs'/'deconvolution-program-inputs'):
        raise ValueError('Owned original raw input required')
    asset=json.loads(Path('configs/deconvolution-program-source-v1.json').read_text())['asset']['sha256']
    raw=validated_input(args.raw_input,original['raw_input']['manifest_sha256'],args.raw_status,original['raw_input']['status_sha256'],asset)
    if raw['source_commit']!=original['raw_input']['source_commit']:raise ValueError('Original raw producer required')
    for name,pin in original['parents'].items():validated_parent(getattr(args,name+'_input'),getattr(args,name+'_status'),pin,root)
    def parent_records(path):
        cases={r['case_id']:r for r in json.loads((path/'cases.json').read_text())}
        audits={r['case_id']:r for r in json.loads((path/'reference-context-audit.json').read_text())}
        fits={r['case_id']:r for r in (json.loads(line) for line in (path/'fit-traces.jsonl').read_text().splitlines()) if r['method']=='strict_free'}
        return {key:{'case':value,'audit':audits[key],'free':fits[key]} for key,value in cases.items()}
    baseline=json.loads(Path(original['parents']['baseline']['protocol']).read_text());cohort=json.loads((args.baseline_input/'cohort.json').read_text())
    baron_plan=json.loads(Path(original['parents']['pancreas']['protocol']).read_text())
    return prepare_precision_cases(sparse.load_npz(args.raw_input/'counts-cells-by-genes.npz'),pd.read_csv(args.raw_input/'metadata.csv.gz'),
        baseline,cohort,parent_records(args.kang_input),sparse.load_npz(args.baron_input/'counts-cells-by-genes.npz'),
        pd.read_csv(args.baron_input/'metadata.csv.gz'),baron_plan,parent_records(args.pancreas_input))


def frozen_count_records(path):
    with gzip.open(Path(path)/'source-validation.jsonl.gz','rt',encoding='utf-8') as f:validation=[json.loads(line) for line in f]
    arrays=np.load(Path(path)/'program-references.npz',allow_pickle=False)
    return arrays,validation,json.loads((Path(path)/'program-audits.json').read_text())
