"""Verified independent mixture cache, generic references and training-only yields."""
import json
from pathlib import Path
import numpy as np
from .download import sha256_file


def load_independent_cache(plan):
    source=Path(plan['source_cache']);c=json.loads((source/'config.json').read_text());d=json.loads((source/'completed.json').read_text())
    s=json.loads(Path('logs/job-'+d['job_id']+'-status.json').read_text())
    if (s['exit_code']!=0 or s['source_commit']!=d['commit'] or c['commit']!=d['commit']
            or d['config_sha256']!=plan['source_config_sha256'] or sha256_file(source/'config.json')!=d['config_sha256']):
        raise ValueError('Exact independently successful normalized source cache required')
    for name,r in d['artifacts'].items():
        p=source/name
        if p.stat().st_size!=r['size'] or sha256_file(p)!=r['sha256']:raise ValueError('Independent cache integrity failed')
    truth=json.loads((source/'truth.json').read_text());folds=json.loads((source/'split.json').read_text())
    if truth['component_order']!=plan['component_order'] or truth['mixtures']!=plan['mixtures'] or set(folds)!=set(plan['mixtures']):
        raise ValueError('Frozen truth/source order must match')
    with np.load(source/'expression.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
    return data,{m:{k:np.asarray(v,dtype=int) for k,v in r.items()} for m,r in folds.items()},d


def generic_reference_profiles(counts, rows, pure_components, components, pseudocount):
    if not np.isfinite(pseudocount) or pseudocount<=0 or components<2:raise ValueError('Positive smoothing and multiple sources required')
    x=np.asarray(counts,dtype=float);rows=np.asarray(rows,dtype=int);pure=np.asarray(pure_components)
    if x.ndim!=2 or len(pure)!=len(x) or len(set(rows))!=len(rows) or np.any(rows<0) or np.any(rows>=len(x)):
        raise ValueError('Aligned unique training references required')
    if not np.isfinite(x).all() or np.any(x<0) or np.any((pure[rows]<0)|(pure[rows]>=components)):
        raise ValueError('Only verified pure references may form source profiles')
    profiles=[]
    for k in range(components):
        selected=rows[pure[rows]==k]
        if not len(selected):raise ValueError('Every source needs a training reference')
        pooled=x[selected].sum(axis=0)+pseudocount;profiles.append(pooled/pooled.sum())
    return np.column_stack(profiles)


def logratio_source_yields(read_shares, labels, groups, floor):
    q,t=np.asarray(read_shares,dtype=float),np.asarray(labels,dtype=float);groups=np.asarray(groups)
    if (q.ndim!=2 or q.shape!=t.shape or len(groups)!=len(q) or not len(q)
            or not np.isfinite(q).all() or np.any(q<0) or not np.isfinite(t).all() or np.any(t<=0)
            or not np.allclose(q.sum(axis=1),1,atol=1e-8,rtol=0)
            or not np.allclose(t.sum(axis=1),1,atol=1e-8,rtol=0) or not np.isfinite(floor) or floor<=0 or floor>=1):
        raise ValueError('Positive known cell-fraction labels and aligned read-share calibration required')
    ratios=np.log(np.maximum(q,floor))-np.log(t)
    centered=ratios-ratios.mean(axis=1,keepdims=True)
    mean=np.mean([centered[groups==g].mean(axis=0) for g in np.unique(groups)],axis=0)
    return {'relative_source_yields':np.exp(mean),'gauge':'geometric mean source yield=1',
            'floored_entries':int(np.sum(q<floor)),'calibration_groups':np.unique(groups).tolist(),
            'scope':'Group-balanced centered log-ratio training calibration; cell-number target, not RNA fraction'}


def nested_composition_roles(fold, groups):
    groups=np.asarray(groups);training=np.asarray(fold['training_mixture'],dtype=int);query=np.asarray(fold['evaluation'],dtype=int)
    refs=np.asarray(fold['reference'],dtype=int)
    if set(training)&set(query) or set(refs)&(set(training)|set(query)) or set(groups[training])&set(groups[query]):
        raise ValueError('Pure references and complete outer compositions must be disjoint')
    return [(g,np.concatenate([refs,training[groups[training]!=g]]),training[groups[training]==g]) for g in np.unique(groups[training])]
