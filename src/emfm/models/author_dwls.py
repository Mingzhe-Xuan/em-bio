"""Pinned, unedited author Python DWLS functions and pure-reference CPM signatures."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from scipy.optimize import nnls
from emfm.data.download import sha256_file

FUNCTIONS=('solve_ols_internal','solve_dampened_wls_j','find_dampening_constant','solve_dampened_wls')


def load_author_dwls(archive_directory, manifest_path):
    spec=json.loads(Path(manifest_path).read_text());archive=Path(archive_directory)/spec['archive_filename']
    if (spec['schema_version']!=1 or spec['repository']!='nygenome/DECONVersation'
            or spec['revision']!='a777bf2dc75b21d7a34b4ce38512ba355959cf53' or spec['functions']!=list(FUNCTIONS)
            or Path(spec['archive_filename']).name!=spec['archive_filename']):
        raise ValueError('Exact pinned author DWLS source manifest required')
    if archive.stat().st_size!=spec['archive_size'] or sha256_file(archive)!=spec['archive_sha256']:
        raise ValueError('Full author source archive integrity required')
    with zipfile.ZipFile(archive) as z:
        if z.namelist()!=[spec['member']]:raise ValueError('Exact unique author module member required')
        payload=z.read(spec['member'])
    blob=hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()
    if len(payload)!=spec['source_size'] or hashlib.sha256(payload).hexdigest()!=spec['source_sha256'] or blob!=spec['publisher_git_blob_sha1']:
        raise ValueError('Full publisher SHA256/Git-blob source integrity required')
    tree=ast.parse(payload.decode('utf-8'));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in FUNCTIONS]
    if [n.name for n in nodes]!=list(FUNCTIONS):raise ValueError('Exact unique original author functions required')
    namespace={'np':np,'nnls':nnls}
    # Preserve the original FunctionDef nodes, including defaults and bodies;
    # the optional Torch/plotting imports of the full module are unused here.
    exec(compile(ast.Module(body=nodes,type_ignores=[]),spec['member'],'exec'),namespace)
    record={k:spec[k] for k in ('repository','revision','source_sha256','publisher_git_blob_sha1','source_url','scope')}
    record['function_ast_sha256']={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in nodes}
    record['functions_extracted_without_edits']=True
    return namespace['solve_dampened_wls'],record


def pure_cpm_signatures(counts, reference, pure_components, components, pseudocount):
    x=counts.toarray() if hasattr(counts,'toarray') else np.asarray(counts)
    x=np.asarray(x,dtype=float);reference=np.asarray(reference,dtype=int);pure=np.asarray(pure_components)
    if (x.ndim!=2 or len(pure)!=len(x) or len(set(reference))!=len(reference)
            or components<2 or np.any(reference<0) or np.any(reference>=len(x))
            or np.any((pure[reference]<0)|(pure[reference]>=components))
            or not np.isfinite(x).all() or np.any(x<0) or not np.isfinite(pseudocount) or pseudocount<=0):
        raise ValueError('Complete nonnegative expression and unique pure reference rows required')
    pooled=[];mean=[]
    for k in range(components):
        rows=reference[pure[reference]==k]
        if not len(rows) or np.any(x[rows].sum(axis=1)<=0):raise ValueError('Positive training libraries for every source required')
        one=x[rows].sum(axis=0)+pseudocount;pooled.append(one/one.sum()*1e6)
        mean.append((x[rows]/x[rows].sum(axis=1,keepdims=True)).mean(axis=0)*1e6)
    return {'pooled-smoothed':np.column_stack(pooled),'mean-library-cpm':np.column_stack(mean)}
