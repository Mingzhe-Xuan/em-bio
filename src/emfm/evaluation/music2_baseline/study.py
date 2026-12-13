"""Frozen original-fold and original-state input reconstruction."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy import sparse


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')


def validate_parent(root,expected_sha):
    from emfm.evaluation.external_baselines.io import validated_method_run
    root=Path(root);m=json.loads((root/'completed.json').read_text())
    return validated_method_run(root,Path('logs/job-'+m['job_id']+'-status.json'),m['source_commit'],expected_sha)


def seal(output,metadata):
    output=Path(output)
    artifacts={str(p.relative_to(output)):{'size':p.stat().st_size,'sha256':digest(p)}
               for p in output.rglob('*') if p.is_file() and p.name!='completed.json'}
    write(output/'completed.json',{**metadata,'complete':True,'artifacts':artifacts,'paper_updated':False})


def actual_auxiliary(source,types,donors,stimulated_by_donor,training,reference_total):
    """Actual training-donor pools; no resampled or labeled compositions."""
    donors=np.asarray(donors,dtype=str);training=list(map(str,training))
    if set(donors)!=set(training) or len(set(training))!=len(training):raise ValueError('Exact actual training donors required')
    if set(stimulated_by_donor)!=set(training):raise ValueError('Both measured conditions for every training donor required')
    rows=[];ids=[];roles=[];totals=[]
    for condition in ['control','case']:
        for donor in training:
            row=np.asarray(source[donors==donor].sum(0)).ravel() if condition=='control' else np.asarray(stimulated_by_donor[donor]).ravel()
            if row.shape!=(source.shape[1],) or not np.isfinite(row).all() or np.any(row<0) or row.sum()<=0:
                raise ValueError('Actual nonnegative donor pools on exact original gene panel required')
            totals.append(float(row.sum()));rows.append(row/row.sum()*reference_total)
            ids.append('source_'+condition+'_'+donor);roles.append(condition)
    return np.stack(rows),ids,roles,totals


def find_original(root,category,expected_sha):
    candidates=[p for p in (Path(root)/'runs'/category).iterdir() if p.is_dir() and (p/'completed.json').exists()
                and digest(p/'completed.json')==expected_sha]
    if len(candidates)!=1:raise ValueError('One exact original producer required: '+category)
    return candidates[0]
