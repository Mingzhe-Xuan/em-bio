"""Label-free features from actual native State token inputs, including zero tokens."""
import numpy as np
from scipy import sparse
import json
from pathlib import Path
from .download import sha256_file


def load_native_token_features(directory, sample_ids):
    directory=Path(directory);c=json.loads((directory/'config.json').read_text());d=json.loads((directory/'completed.json').read_text())
    if not c.get('save_native_inputs'):raise ValueError('An explicitly captured native input cache is required')
    p=directory/'native_inputs.npz';asset=d['artifacts']['native_inputs.npz']
    if p.stat().st_size!=asset['size'] or sha256_file(p)!=asset['sha256']:raise ValueError('Captured native input integrity failed')
    with np.load(p,allow_pickle=False) as z:
        if z['cell_ids'].tolist()!=list(sample_ids) or z['masks'].dtype!=bool or z['masks'].shape!=z['token_ids'].shape or z['masks'][:,0].any():
            raise ValueError('Exact native sample order, mask and CLS axes required')
        return native_token_features(z['token_ids'],z['weights'],int(z['protein_rows']))


def verify_native_replay(first, second, tolerance=1e-4):
    maximum=0.
    for key in ('cell_ids','pooled_ids'):np.testing.assert_array_equal(first[key],second[key])
    for key in ('embeddings','pooled_embeddings'):
        a,b=np.asarray(first[key]),np.asarray(second[key])
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Exact finite replay dimensions required')
        maximum=max(maximum,float(np.max(np.abs(a-b))))
    if maximum>tolerance:raise ValueError('New native input capture changed original encoding beyond the declared tolerance')
    return {'maximum_absolute_embedding_difference':maximum,'tolerance':tolerance,
            'scope':'Same sample/reference encodings and model; <=1e-4 accommodates BF16 last-bit execution variation, not retraining'}


def native_token_features(token_ids, weights, protein_rows):
    ids=np.asarray(token_ids);w=np.asarray(weights,dtype=float)
    if (ids.ndim!=2 or ids.shape!=w.shape or ids.shape[1]<2 or not len(ids)
            or not np.issubdtype(ids.dtype,np.integer) or protein_rows<1
            or np.any(ids<0) or np.any(ids>=protein_rows) or not np.isfinite(w).all() or np.any(w<0)):
        raise ValueError('Complete finite native token/weight axes and valid protein row IDs required')
    # Bag features preserve repeated gene inputs only when each gene carries one
    # weight, as in the publisher collator. CLS is a separate learned token.
    for row,values in zip(ids[:,1:],w[:,1:]):
        order=np.argsort(row,kind='stable');same=np.diff(row[order])==0
        if np.any(np.diff(values[order])[same]!=0):
            raise ValueError('Repeated gene tokens must share their source weight')
    n,length=ids[:,1:].shape;rows=np.repeat(np.arange(n),length);genes=ids[:,1:].ravel()
    matrix=sparse.csr_matrix((np.concatenate([w[:,1:].ravel(),np.ones(n*length),w[:,0]]),
        (np.concatenate([rows,rows,np.arange(n)]),np.concatenate([genes,genes+protein_rows,np.full(n,2*protein_rows)]))),
        shape=(n,2*protein_rows+1))
    matrix.eliminate_zeros()
    return matrix
