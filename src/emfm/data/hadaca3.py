"""Audit original paired HADACA3 HDF5 axes and numeric units without fitting."""
from pathlib import Path
import hashlib
import h5py
import numpy as np


def _axis(handle, key):
    raw = handle[key][...]
    if raw.ndim != 1:
        raise ValueError('One-dimensional axis required: ' + key)
    result = [x.decode('utf-8') if isinstance(x, bytes) else str(x) for x in raw]
    if any(not x.strip() for x in result) or len(set(result)) != len(result):
        raise ValueError('Unique nonempty axis required: ' + key)
    return result


def _permutation(actual, desired, name):
    if set(actual) != set(desired):
        raise ValueError('Exact axis set mismatch: ' + name)
    positions = {name: i for i, name in enumerate(actual)}
    return [positions[name] for name in desired]


def _matrix(handle, key, rows, columns):
    values = np.asarray(handle[key][...], dtype=float)
    if values.shape != (len(rows), len(columns)):
        raise ValueError('Matrix/axis shape mismatch: ' + key)
    return values


def numeric_summary(values):
    finite = np.isfinite(values); observed = values[finite]
    return {'shape': list(values.shape), 'nonfinite': int((~finite).sum()),
            'negative': int((observed < 0).sum()),
            'above_one': int((observed > 1).sum()),
            'minimum': float(observed.min()) if observed.size else None,
            'maximum': float(observed.max()) if observed.size else None,
            'noninteger_fraction_observed': float(np.mean(np.abs(observed-np.rint(observed)) > 1e-8)) if observed.size else None,
            'row_total_min': float(np.min(values.sum(axis=1))) if finite.all() else None,
            'row_total_max': float(np.max(values.sum(axis=1))) if finite.all() else None}


def audit_hadaca3(directory):
    directory = Path(directory)
    with h5py.File(directory/'ref.h5', 'r') as handle:
        components = _axis(handle, 'ref_bulkRNA/cell_types')
        genes = _axis(handle, 'ref_bulkRNA/genes'); probes = _axis(handle, 'ref_met/CpG_sites')
        met_components = _axis(handle, 'ref_met/cell_types')
        met_order = _permutation(met_components, components, 'reference components')
        rna_ref = _matrix(handle, 'ref_bulkRNA/data', components, genes)
        dna_ref = _matrix(handle, 'ref_met/data', met_components, probes)[met_order]
    result = {'scope': 'Unfitted paired bulk axis/numeric audit; integer values cannot establish raw-count provenance.',
              'components': components, 'gene_count': len(genes), 'probe_count': len(probes),
              'reference_dna_component_permutation': met_order,
              'reference_rna': numeric_summary(rna_ref), 'reference_dna': numeric_summary(dna_ref), 'halves': {}}
    fingerprints = {}; samples = {}
    for half in (1, 2):
        with h5py.File(directory/f'mixes{half}_invitro_pdac.h5', 'r') as handle:
            ids = _axis(handle, 'mix_rna/samples'); met_ids = _axis(handle, 'mix_met/samples')
            rna_genes = _axis(handle, 'mix_rna/genes'); met_probes = _axis(handle, 'mix_met/CpG_sites')
            orders = {'rna_genes': _permutation(rna_genes, genes, 'RNA genes'),
                      'dna_samples': _permutation(met_ids, ids, 'paired samples'),
                      'dna_probes': _permutation(met_probes, probes, 'DNAm probes')}
            rna = _matrix(handle, 'mix_rna/data', ids, rna_genes)[:, orders['rna_genes']]
            dna = _matrix(handle, 'mix_met/data', met_ids, met_probes)[np.ix_(orders['dna_samples'], orders['dna_probes'])]
        with h5py.File(directory/f'groundtruth{half}_invitro_pdac.h5', 'r') as handle:
            truth_ids = _axis(handle, 'groundtruth/samples'); truth_types = _axis(handle, 'groundtruth/genes')
            orders['truth_samples'] = _permutation(truth_ids, ids, 'truth samples')
            orders['truth_components'] = _permutation(truth_types, components, 'truth components')
            truth = _matrix(handle, 'groundtruth/data', truth_ids, truth_types)[np.ix_(orders['truth_samples'], orders['truth_components'])]
        samples[half] = ids
        fingerprints[half] = {hashlib.sha256(row.tobytes()).hexdigest() for row in rna}
        result['halves'][str(half)] = {'sample_ids': ids, 'permutations': orders,
            'rna': numeric_summary(rna), 'dna': numeric_summary(dna), 'truth': numeric_summary(truth),
            'truth_on_simplex': bool(np.isfinite(truth).all() and (truth >= 0).all() and np.allclose(truth.sum(axis=1), 1, rtol=0, atol=1e-6)),
            'role': 'training' if half == 1 else 'held-out evaluation'}
    result['sample_ids_shared_between_halves'] = sorted(set(samples[1]) & set(samples[2]))
    result['exact_rna_profiles_shared_between_halves'] = len(fingerprints[1] & fingerprints[2])
    result['raw_count_provenance_verified'] = False
    result['benchmark_frozen'] = False
    return result
