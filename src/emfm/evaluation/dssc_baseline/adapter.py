"""Source-only preprocessing and explicitly scaled DSSC task readouts."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment


def simplex(a):
    a = np.asarray(a, float)
    if a.ndim != 2 or not np.isfinite(a).all() or np.any(a < 0) or np.any(a.sum(axis=1) <= 0):
        raise ValueError('Finite nonnegative rows with positive mass required')
    return a / a.sum(axis=1, keepdims=True)


def source_profile(source, types, k):
    source = sparse.csr_matrix(source, dtype=float)
    types = np.asarray(types)
    if (len(types) != source.shape[0] or not np.isfinite(source.data).all()
            or np.any(source.data < 0) or set(types.tolist()) != set(range(k))):
        raise ValueError('Aligned actual source rows and complete type labels required')
    mass = np.asarray(source.sum(axis=1)).ravel()
    keep = mass > 0
    x = source[keep].multiply(1e6 / mass[keep, None]).tocsr()
    return np.column_stack([np.asarray(x[types[keep] == j].mean(axis=0)).ravel() for j in range(k)])


def preprocess(queries, source, types, k, settings):
    x = np.asarray(queries, float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError('At least two actual nonnegative bulk columns required')
    profile = source_profile(source, types, k)
    if profile.shape != (x.shape[1], k) or k < 2:
        raise ValueError('Same fixed full gene axis and multiple types required')
    choices = []
    supported = np.all(x > 0, axis=0) if settings.get('require_query_detection_in_all_samples', False) else np.ones(x.shape[1], bool)
    for j in range(k):
        other = np.max(np.delete(profile, j, axis=1), axis=1)
        score = np.log2((profile[:, j] + 1) / (other + 1))
        eligible = np.flatnonzero(supported & (score >= settings['minimum_log2fc']) &
                                  (profile[:, j] >= settings['minimum_cpm']))
        order = np.lexsort((eligible, -score[eligible]))
        choices.extend(eligible[order[:settings['markers_per_type']]].tolist())
    selected = np.array(sorted(set(choices)), dtype=int)
    before_variance = len(selected)
    selected = selected[np.var(x[:, selected], axis=0) > 0]
    if len(selected) % 2:
        selected = selected[:-1]
    if len(selected) < settings['minimum_genes']:
        raise ValueError('Insufficient source markers with query-batch variation')
    retained = profile[selected].sum(axis=0) / profile.sum(axis=0)
    if np.any(retained <= 0):
        raise ValueError('Every type needs positive retained RNA mass')
    bulk = simplex(x[:, selected]) * 1e6
    reference = simplex(profile[selected].T).T * 1e6
    if np.any(np.var(bulk, axis=0) <= 0):
        raise ValueError('Selected-panel normalization produced a constant gene')
    return bulk, reference, selected, retained, {
        'full_genes': x.shape[1], 'source_marker_union': before_variance,
        'retained_genes': len(selected), 'actual_bulk_columns': len(x),
        'query_detection_filter': bool(settings.get('require_query_detection_in_all_samples', False)),
        'retained_source_rna_share': retained.tolist(),
        'selection_uses_composition_labels': False}


def reference_assignment(c, reference):
    c, reference = np.asarray(c, float), np.asarray(reference, float)
    if c.shape != reference.shape or c.ndim != 2:
        raise ValueError('Aligned expression profiles required')
    scores = np.corrcoef(c.T, reference.T)[:c.shape[1], c.shape[1]:]
    if not np.isfinite(scores).all():
        raise ValueError('Finite reference correlations required for type assignment')
    rows, cols = linear_sum_assignment(-scores)
    order = rows[np.argsort(cols)]
    return order, scores


def readouts(c, p, reference, retained):
    order, scores = reference_assignment(c, reference)
    c, p = np.asarray(c)[:, order], np.asarray(p)[order]
    native = simplex(p.T)
    selected_rna = simplex((p * c.sum(axis=0)[:, None]).T)
    retained = np.asarray(retained, float)
    if retained.shape != (c.shape[1],) or np.any(retained <= 0) or np.any(retained > 1 + 1e-10):
        raise ValueError('Explicit source retained-panel mass required')
    return {'full-rna': simplex(selected_rna / retained), 'author-p': native,
            'selected-rna': selected_rna}, order, scores


def verified_author(cache, manifest):
    spec = manifest['methods']['dssc']
    root = Path(cache) / 'dssc' / spec['revision']
    for item in spec['files']:
        path = root / item['path']
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Author source path escapes cache')
        raw = path.read_bytes()
        if (len(raw) != item['size'] or hashlib.sha256(raw).hexdigest() != item['sha256']
                or hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() != item['git_blob_sha1']):
            raise ValueError('Unmodified pinned DSSC author files required')
    return root


def fit(queries, source, types, k, protocol, author, rscript, output, seed):
    started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    bulk, reference, genes, retained, detail = preprocess(queries, source, types, k, protocol['preprocessing'])
    np.savez_compressed(output / 'preprocessing.npz', selected_gene_positions=genes,
                        reference=reference, retained_source_share=retained)
    np.savetxt(output / 'queries.tsv', bulk.T, delimiter='\t')
    np.savetxt(output / 'reference.tsv', reference, delimiter='\t')
    core = Path(__file__).resolve().parents[4] / 'scripts/dssc_baseline/core.R'
    def r_path(path):
        return os.path.relpath(path, Path.cwd()).replace('\\', '/') if os.name == 'nt' else str(path)
    command = [str(rscript), '--vanilla', r_path(core),
               r_path(author), r_path(output), str(seed), str(protocol['cv']['folds']),
               str(protocol['cv']['max_iter']), str(protocol['cv']['tolerance']),
               str(protocol['final_fit']['max_iter']), str(protocol['final_fit']['tolerance']),
               *[','.join(map(str, protocol['cv'][name])) for name in ['lambda1', 'lambda2', 'lambdaC']]]
    if os.name != 'nt' and Path('/usr/bin/time').exists():
        command = ['/usr/bin/time', '-v', '-o', str(output / 'R-resource.txt'), *command]
    process = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                             timeout=21600, env={**os.environ, 'LC_ALL': 'C', 'LANG': 'C'})
    (output / 'native.stdout.txt').write_text(process.stdout, encoding='utf-8')
    (output / 'native.stderr.txt').write_text(process.stderr, encoding='utf-8')
    if process.returncode:
        raise RuntimeError('DSSC author process failed: ' + process.stderr[-1500:])
    c = np.loadtxt(output / 'C.tsv', delimiter='\t', ndmin=2)
    p = np.loadtxt(output / 'P.tsv', delimiter='\t', ndmin=2)
    predictions, order, scores = readouts(c, p, reference, retained)
    native = np.genfromtxt(output / 'fit-summary.csv', delimiter=',', names=True)
    native = {name: float(native[name]) for name in native.dtype.names}
    qualified = native['iterations'] < protocol['final_fit']['max_iter']
    detail.update(native=native, qualified=bool(qualified), type_order=order.tolist(),
                  reference_correlations=scores.tolist(), seed=int(seed),
                  total_fit_seconds=perf_counter() - started,
                  readout_assumption=protocol['readout_assumption'])
    (output / 'author-detail.json').write_text(json.dumps(detail, indent=2), encoding='utf-8')
    return predictions, bool(qualified), detail
