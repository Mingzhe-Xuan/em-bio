from pathlib import Path
import csv
import hashlib
import json
import os
import subprocess
from time import perf_counter

import numpy as np

from emfm.evaluation.dssc_baseline.adapter import source_profile, simplex, readouts


def source_candidates(queries, source, types, k, settings):
    x = np.asarray(queries, float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError('At least two finite nonnegative permitted batch rows required')
    profile = source_profile(source, types, k)
    if k < 2 or profile.shape != (x.shape[1], k):raise ValueError('Exact gene/type axes required')
    selected = []
    for j in range(k):
        other = np.max(np.delete(profile, j, axis=1), axis=1)
        fc = np.log2((profile[:, j] + 1) / (other + 1))
        ids = np.flatnonzero((fc >= settings['minimum_log2fc']) & (profile[:, j] >= settings['minimum_cpm']) & np.any(x > 0, axis=0))
        selected.extend(ids[np.lexsort((ids, -fc[ids]))[:settings['markers_per_type']]].tolist())
    selected = np.asarray(sorted(set(selected)), int)
    if len(selected) < settings['minimum_genes']:
        raise ValueError('Insufficient source-supported marker genes')
    retained = profile[selected].sum(axis=0) / profile.sum(axis=0)
    return simplex(x[:, selected]).T * 1e6, simplex(profile[selected].T).T * 1e6, selected, retained


def rscript_call(mode, author, out, seed, extra, rscript):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parents[4] / 'scripts/dssc_major/native.R'
    def path(p):return os.path.relpath(p, Path.cwd()).replace('\\', '/') if os.name == 'nt' else str(p)
    cmd = [str(rscript), '--vanilla', path(script), mode, path(author), path(out), str(seed),
           *[path(a) if isinstance(a, Path) else str(a) for a in extra]]
    began = perf_counter()
    run = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                         env={**os.environ, 'LC_ALL': 'C', 'LANG': 'C'}, timeout=21600)
    (out/'stdout.txt').write_text(run.stdout, encoding='utf-8');(out/'stderr.txt').write_text(run.stderr, encoding='utf-8')
    if run.returncode:raise RuntimeError('Pinned DSSC native stage failed: '+run.stderr[-2000:])
    return perf_counter()-began


def prepare_arrays(queries, source, types, k, settings, author, out, seed, rscript):
    out = Path(out);out.mkdir(parents=True, exist_ok=False)
    bulk, ref, positions, mass = source_candidates(queries, source, types, k, settings)
    np.savetxt(out/'candidate-bulk.tsv', bulk, delimiter='\t')
    np.savetxt(out/'candidate-reference.tsv', ref, delimiter='\t')
    rscript_call('prepare', author, out, seed, ['2,5', settings['minimum_genes']], rscript)
    keep = np.loadtxt(out/'kept-candidate-positions.tsv', dtype=int, ndmin=1)
    within = np.loadtxt(out/'within-candidate-reference-mass.tsv', ndmin=1)
    np.savez_compressed(out/'panel.npz', positions=positions[keep], retained=mass*within,
                        reference=np.loadtxt(out/'reference.tsv', ndmin=2, delimiter='\t'))
    return {'candidate_genes':len(positions),'retained_genes':len(keep),'batch_rows':len(queries),
            'support_rule':'finite exact native masked variation for both 2 and 5 folds; no composition labels'}


def csv_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return [{k:float(v) if v not in ['NA','NaN',''] else float('nan') for k,v in row.items()} for row in csv.DictReader(stream)]


def select_parameters(rows, selector, plan):
    paper = set(plan['lambdaC_paper']);code = set(plan['lambdaC_code'])
    valid = []
    for row in rows:
        if selector == 'quick-pcc':allow = row['folds']==2
        else:
            allow = row['folds']==5 and row['lambdaC'] in (code if selector=='code-pcc' else paper)
        if selector=='paper-positive':allow = allow and row['lambda1']>0 and row['lambda2']>0
        score = row['RMSE.T'] if selector=='paper-rmse' else row['PCC.C']
        if allow and np.isfinite(score):valid.append(row)
    if not valid:raise ValueError('No finite source-only CV score for '+selector)
    # Match the author's lambda1/lambda2/lambdaC loop and first-tie rule.
    l1 = plan['lambda_graph'];l2 = l1
    order = plan['lambdaC_quick'] if selector=='quick-pcc' else plan['lambdaC_code'] if selector=='code-pcc' else plan['lambdaC_paper']
    valid.sort(key=lambda r:(l1.index(r['lambda1']),l2.index(r['lambda2']),order.index(r['lambdaC'])))
    chosen = min(valid,key=lambda r:r['RMSE.T']) if selector=='paper-rmse' else max(valid,key=lambda r:r['PCC.C'])
    fields=['lambda1','lambda2','lambdaC','folds','RMSE.C','PCC.C','RMSE.T','PCC.T']
    return {k:chosen[k] for k in ['lambda1','lambda2','lambdaC']},{k:chosen[k] for k in fields if k in chosen}


def validate_candidates(rows, plan):
    full=[r for r in rows if r['folds']==5];quick=[r for r in rows if r['folds']==2]
    expected={(a,b,c) for a in plan['lambda_graph'] for b in plan['lambda_graph'] for c in plan['lambdaC_union']}
    quick_expected={(a,b,c) for a in [0,.001] for b in [0,.001] for c in plan['lambdaC_quick']}
    keys=lambda data:{(r['lambda1'],r['lambda2'],r['lambdaC']) for r in data}
    if len(full)!=len(expected) or keys(full)!=expected or len(quick)!=len(quick_expected) or keys(quick)!=quick_expected:
        raise ValueError('Complete unique full and quick candidate grids required, including invalid scores')


def fit_prepared(prepared, author, out, seed, parameters, maximum, tolerance, rscript):
    out = Path(out);out.mkdir(parents=True,exist_ok=False)
    seconds = rscript_call('fit',author,out,seed,[Path(prepared).resolve(),maximum,tolerance,
        parameters['lambda1'],parameters['lambda2'],parameters['lambdaC']],rscript)
    c=np.loadtxt(out/'C.tsv',ndmin=2,delimiter='\t');p=np.loadtxt(out/'P.tsv',ndmin=2,delimiter='\t')
    with np.load(Path(prepared)/'panel.npz',allow_pickle=False) as z:
        values,order,score=readouts(c,p,z['reference'],z['retained'])
    detail=csv_rows(out/'fit.csv')[0]
    detail.update(parameters=parameters,seconds_including_process=seconds,type_order=order.tolist())
    return values,detail['iterations']<maximum,detail
