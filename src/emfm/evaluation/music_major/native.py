"""An explicit unit-aware adapter; the author inference functions stay pinned."""
import hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
from scipy.io import mmwrite
from threadpoolctl import threadpool_limits
from emfm.evaluation.music2_baseline.native import verify_author
from emfm.evaluation.music2_baseline.contracts import source_rna_readout
from .contracts import reference_view,probe_weights,native_R_seed


def infer(source,types,groups,queries,ids,k,*,author,rscript,r_library,output,mode='music',
          unit='single-cell',seed=20261214,control_seed=20261214,design='cohort',roles=None,
          probes=32,case_probe_policy='structural',balance_library=True,cache_basis=True,
          excluded=None,allow_dropped_types=False):
    if not os.environ.get('SLURM_JOB_ID'):raise ValueError('Actual inference requires Slurm')
    if mode not in ['music','music2-t','music2-legacy'] or design not in ['cohort','individual','native-conditions']:
        raise ValueError('Explicit native function and working design required')
    raw=np.asarray(queries,float);ids=list(map(str,ids))
    if (raw.ndim!=2 or len(raw)!=len(ids) or len(set(ids))!=len(ids) or raw.shape[1]!=source.shape[1]
            or not np.isfinite(raw).all() or np.any(raw<0) or np.any(raw.sum(1)<=0)):
        raise ValueError('All unchanged nonnegative query vectors and unique identities required')
    code=Path(__file__).resolve().parents[4]
    verify_author(author,json.loads((code/'configs/music2-baseline-v1.json').read_text()))
    view,t,g,provenance=reference_view(source,types,groups,k,unit,excluded)
    if design=='native-conditions':
        if roles is None or set(roles)!=set(['control','case']) or min(list(roles).count(v) for v in ['control','case'])<4:
            raise ValueError('Actual two-condition observations required')
        if balance_library:raise ValueError('Native condition replication preserves original count vectors')
    elif roles is not None:raise ValueError('Reference-probe domains do not use phenotype or biological condition labels')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    n=max(int(probes),2*k+2);weights,case_weights=probe_weights(k,n,int(control_seed))
    with threadpool_limits(limits=1):mmwrite(out/'reference.mtx',view.T.tocoo())
    for name,values,fmt in [('types.tsv',t,'%d'),('groups.tsv',g,'%s')]:np.savetxt(out/name,values,fmt=fmt)
    np.savetxt(out/'queries.tsv',raw,delimiter='\t')
    np.savetxt(out/'control-weights.tsv',weights,delimiter='\t')
    np.savetxt(out/'case-weights.tsv',case_weights,delimiter='\t')
    (out/'roles.tsv').write_text('\n'.join([] if roles is None else roles)+'\n')
    request={'mode':mode,'unit':unit,'seed':int(seed),'native_seed':native_R_seed(seed),
        'native_seed_mapping':'uint32 modulo R integer maximum, before integer conversion','k':k,'design':design,'probes':n,
        'case_probe_policy':case_probe_policy,'balance_library':bool(balance_library),'cache_basis':bool(cache_basis),
        'allow_dropped_types':bool(allow_dropped_types),'query_count':len(ids),'control_seed':int(control_seed),
        'query_ids':ids,'source_provenance':provenance,'excluded_donor':excluded,
        'phenotype_or_evaluation_truth_supplied':False,'query_sha256':hashlib.sha256(np.asarray(raw,dtype='<f8').tobytes()).hexdigest()}
    (out/'request.json').write_text(json.dumps(request,indent=2))
    command=[str(rscript),'--vanilla',str(code/'scripts/music_major/native.R'),str(author),str(out),str(r_library)]
    process=subprocess.run(command,capture_output=True,text=True,timeout=43200,
        env={**os.environ,'EMFM_MUSIC2_LIBRARY':str(r_library),'LC_ALL':'C',
             'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
    (out/'stdout.txt').write_text(process.stdout);(out/'stderr.txt').write_text(process.stderr)
    if process.returncode:raise RuntimeError('MuSiC-family adapter failed; complete diagnostics retained: '+process.stderr[-1800:])
    detail=json.loads((out/'status.json').read_text());alpha=np.loadtxt(out/'coefficients.tsv',delimiter='\t',ndmin=2)
    mass=np.loadtxt(out/'full-source-yields.tsv',ndmin=1)
    if alpha.shape!=(len(ids),k):raise ValueError('Complete original query/type axes required')
    valid=np.isfinite(alpha).all(1)&(alpha>=0).all(1)&np.isclose(alpha.sum(1),1,atol=1e-7,rtol=0)
    q=np.full_like(alpha,np.nan)
    if valid.any():q[valid]=source_rna_readout(alpha[valid],mass)
    stopped=np.asarray(detail['author_stopped'],bool)
    if stopped.shape!=(len(ids),):raise ValueError('Per-observed-query stop flags required')
    np.savez_compressed(out/'predictions.npz',prediction=q,native_coefficients=alpha,source_yield=mass,
                        budget_valid=valid,author_stopped=stopped,ids=np.asarray(ids))
    return q,valid,stopped,detail
