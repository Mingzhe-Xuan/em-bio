"""Unedited pinned DECONVersation NNLS entry; optional backends are unused."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .author_dwls import load_author_dwls


def load_author_nnls(archive_directory, manifest_path):
    _, record = load_author_dwls(archive_directory, manifest_path)
    spec = json.loads(Path(manifest_path).read_text())
    with zipfile.ZipFile(Path(archive_directory) / spec['archive_filename']) as archive:
        tree = ast.parse(archive.read(spec['member']).decode('utf-8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_deconv']
    if len(nodes) != 1:
        raise ValueError('Exact unique pinned author run_deconv required')
    namespace = {'np': np, 'pd': pd, 'nnls': nnls}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), spec['member'], 'exec'), namespace)
    entry = namespace['run_deconv']
    if entry.__defaults__ != ('nnls', True):
        raise ValueError('Original author NNLS and normalization defaults required')
    record = {**record, 'entry_point': 'run_deconv', 'solver': 'nnls', 'normalize': True,
              'entry_ast_sha256': hashlib.sha256(ast.dump(nodes[0], include_attributes=False).encode()).hexdigest(),
              'scope': 'Unedited author normalized NNLS function on native features; not the complete paper pipeline or fine-tuning'}
    return entry, record


def author_nnls_fractions(entry, signature, observations, component_names, sample_ids):
    signature, observations = np.asarray(signature), np.asarray(observations)
    if (signature.ndim != 2 or observations.ndim != 2 or signature.shape[0] != observations.shape[1]
            or signature.shape[1] != len(component_names) or len(observations) != len(sample_ids)
            or len(set(component_names)) != len(component_names) or len(set(sample_ids)) != len(sample_ids)
            or not np.isfinite(signature).all() or not np.isfinite(observations).all()):
        raise ValueError('Exact finite feature/sample/component axes required')
    columns = ['feature-' + str(i) for i in range(signature.shape[0])]
    result = entry(pd.DataFrame(observations.T, index=columns, columns=sample_ids),
                   pd.DataFrame(signature, index=columns, columns=component_names), solver='nnls', normalize=True)
    if result.index.tolist() != list(sample_ids) or result.columns.tolist() != list(component_names):
        raise ValueError('Author output axes must preserve the requested order')
    fractions = result.to_numpy(dtype=float)
    if (not np.isfinite(fractions).all() or np.any(fractions < 0)
            or not np.allclose(fractions.sum(axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError('Author NNLS produced an invalid fraction, including an all-zero coefficient row')
    return fractions
