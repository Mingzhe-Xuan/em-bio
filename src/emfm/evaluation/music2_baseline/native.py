"""Invoke unchanged GPL author functions with explicit provenance and units."""
import json,os,subprocess
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.io import mmwrite
from .contracts import validate_reference,source_rna_readout,ordered_predictions


def verify_author(root,plan):
    import hashlib
    root=Path(root)
    for name,item in plan['files'].items():
        p=root/name
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):raise ValueError('Task-owned author source required')
        data=p.read_bytes()
        if len(data)!=item['size'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
            raise ValueError('Exact unchanged MuSiC author files required')


def infer(source,types,donors,queries,ids,roles,n_types,*,author,rscript,r_library,output,seed,mode,excluded=None,compressed_reference=False,dense_reference=False):
    if type(compressed_reference) is not bool:raise ValueError('Explicit storage representation option required')
    if type(dense_reference) is not bool or (dense_reference and compressed_reference):raise ValueError('One declared reference representation required')
    validate_reference(types,donors,n_types,excluded)
    source=sparse.csr_matrix(source);queries=np.asarray(queries,float)
    if (queries.ndim!=2 or source.shape[1]!=queries.shape[1] or len(ids)!=len(queries)
            or len(set(ids))!=len(ids) or len(roles)!=len(ids)
            or not np.isfinite(queries).all() or np.any(queries<0) or np.any(queries.sum(1)<=0)
            or not np.isfinite(source.data).all() or np.any(source.data<0)):
        raise ValueError('Nonnegative aligned actual reference/query counts required')
    if mode not in ['music','music2']:raise ValueError('Declared author function required')
    if mode=='music2' and (set(roles)!=set(['control','case']) or min(list(roles).count(r) for r in ['control','case'])<4):
        raise ValueError('Actual two-condition cohorts with resampling support required')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):mmwrite(out/'reference.mtx',source.T.tocoo())
    np.savetxt(out/'queries.tsv',queries,delimiter='\t')
    np.savetxt(out/'types.tsv',np.asarray(types,int),fmt='%d')
    np.savetxt(out/'donors.tsv',np.asarray(donors,str),fmt='%s')
    np.savetxt(out/'ids.tsv',np.asarray(ids,str),fmt='%s')
    np.savetxt(out/'roles.tsv',np.asarray(roles,str),fmt='%s')
    (out/'call.json').write_text(json.dumps({'function':mode,'seed':seed,'actual_reference_rows':source.shape[0],
        'query_rows':len(ids),'excluded_donor':excluded,'truth_or_phenotype_passed':False}))
    script=Path(__file__).resolve().parents[4]/'scripts/music2_baseline/native.R'
    cmd=[str(rscript),'--vanilla',str(script),str(author),str(out),mode,str(seed),str(n_types)]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=21600,
        env={**os.environ,'R_LIBS_USER':str(r_library),'EMFM_MUSIC2_LIBRARY':str(r_library),
             'EMFM_MUSIC2_COMPRESSED_REFERENCE':'1' if compressed_reference else '0',
             'EMFM_MUSIC2_DENSE_REFERENCE':'1' if dense_reference else '0','LC_ALL':'C'})
    (out/'stdout.txt').write_text(r.stdout);(out/'stderr.txt').write_text(r.stderr)
    if r.returncode:raise RuntimeError('Native '+mode+' failed; full diagnostics retained: '+r.stderr[-1400:])
    detail=json.loads((out/'status.json').read_text())
    observed=(out/'output-ids.txt').read_text().splitlines()
    p=ordered_predictions(np.loadtxt(out/'cell-fractions.tsv',delimiter='\t',ndmin=2),observed,ids)
    mass=np.loadtxt(out/'full-source-yields.tsv',ndmin=1)
    q=source_rna_readout(p,mass)
    np.savez_compressed(out/'predictions.npz',native_cell_fraction=p,source_yield_RNA=q,source_yield=mass,ids=np.asarray(ids))
    return p,q,detail
