"""Replay standard heads from verified source rows without duplicating training data."""
import hashlib
import json

import numpy as np


def _training_features(features,rows,model):
    x=np.asarray(features,dtype=float);rows=np.asarray(rows)
    if (x.ndim!=2 or not x.shape[1] or rows.ndim!=1 or not len(rows)
            or not np.issubdtype(rows.dtype,np.integer) or len(set(rows.tolist()))!=len(rows)
            or np.any(rows<0) or np.any(rows>=len(x)) or not np.isfinite(x[rows]).all()
            or np.asarray(model['feature_mean']).shape!=(x.shape[1],)
            or np.asarray(model['feature_scale']).shape!=(x.shape[1],)
            or not np.isfinite(model['feature_mean']).all() or not np.isfinite(model['feature_scale']).all()
            or np.any(np.asarray(model['feature_scale'])<=0)):
        raise ValueError('Exact finite source features, normalization and unique training rows required')
    z=np.ascontiguousarray((x[rows]-model['feature_mean'])/model['feature_scale'],dtype='<f8')
    digest=hashlib.sha256(json.dumps(list(z.shape),separators=(',',':')).encode()+z.tobytes()).hexdigest()
    return z,digest


def pack_readout(model,features,training_rows):
    z,digest=_training_features(features,training_rows,model)
    kernel='rbf' if 'bandwidth' in model else 'linear'
    if kernel=='rbf' and not np.array_equal(z,model['training_features_standardized']):
        raise ValueError('Saved kernel rows must exactly replay original standardized training features')
    packed={key:value for key,value in model.items() if key!='training_features_standardized'}
    packed.update(checkpoint_kernel=np.asarray(kernel),checkpoint_training_rows=np.asarray(training_rows,dtype=np.int64),
                  checkpoint_training_sha256=np.asarray(digest))
    return packed


def restore_readout(saved,features,expected_training_rows):
    model={key:value for key,value in saved.items() if not key.startswith('checkpoint_')}
    rows=np.asarray(saved['checkpoint_training_rows']);expected=np.asarray(expected_training_rows)
    if rows.shape!=expected.shape or not np.array_equal(rows,expected):
        raise ValueError('Checkpoint must use the exact independently declared training rows and order')
    z,digest=_training_features(features,rows,model)
    if str(np.asarray(saved['checkpoint_training_sha256']).item())!=digest:
        raise ValueError('Source training-feature SHA does not match the fitted checkpoint')
    kernel=str(np.asarray(saved['checkpoint_kernel']).item())
    if kernel=='rbf' and 'bandwidth' in model:model['training_features_standardized']=z
    elif kernel!='linear' or 'bandwidth' in model:raise ValueError('Exact saved kernel type required')
    return model
