"""Label-free native-vocabulary alignment and verified mixture representation caches."""

import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np
from scipy import sparse

from .download import sha256_file


class _DictionaryUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError('Only the publisher plain string dictionary is accepted')


def load_symbol_dictionary(archive_directory, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    archive = Path(archive_directory)/manifest['archive_filename']
    if (archive.stat().st_size != manifest['archive_size']
            or sha256_file(archive) != manifest['archive_sha256']):
        raise ValueError('Publisher dictionary source archive integrity failed')
    name = 'geneformer/gene_name_id_dict_gc104M.pkl'
    spec = next(a for a in manifest['assets'] if a['path'] == name)
    with zipfile.ZipFile(archive) as handle:
        payload = handle.read(manifest['archive_prefix']+'/'+name)
    if len(payload) != spec['size'] or hashlib.sha256(payload).hexdigest() != spec['sha256']:
        raise ValueError('Publisher symbol dictionary integrity failed')
    mapping = _DictionaryUnpickler(io.BytesIO(payload)).load()
    if not isinstance(mapping, dict) or not mapping or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in mapping.items()):
        raise ValueError('Plain symbol-to-Ensembl string mapping required')
    return mapping, {'dictionary_sha256':spec['sha256'], 'source_revision':manifest['revision'],
                     'source_archive_sha256':manifest['archive_sha256']}


def align_native_symbols(counts, gene_ids, symbol_to_ensembl, native_symbols):
    counts = sparse.csr_matrix(counts)
    gene_ids = np.asarray(gene_ids, dtype=str)
    if (counts.shape[1] != len(gene_ids) or len(set(gene_ids)) != len(gene_ids)
            or not np.isfinite(counts.data).all() or np.any(counts.data < 0)
            or np.any(counts.data != np.rint(counts.data))):
        raise ValueError('Exact unique gene axis and raw integer counts required')
    native = set(native_symbols); inverse = {}
    for symbol, ensembl in symbol_to_ensembl.items():
        if symbol in native:
            inverse.setdefault(ensembl.split('.')[0], set()).add(symbol)
    assignments = []
    for gene in gene_ids:
        candidates = inverse.get(gene.split('.')[0], set())
        assignments.append(next(iter(candidates)) if len(candidates) == 1 else None)
    symbols = np.asarray(sorted({s for s in assignments if s is not None}), dtype=str)
    if not len(symbols):
        raise ValueError('No unambiguous exact native symbols')
    lookup = {s:i for i,s in enumerate(symbols)}
    index = np.asarray([lookup.get(s, -1) for s in assignments], dtype=np.int64)
    visible = index >= 0
    matrix = sparse.csr_matrix((np.ones(visible.sum(), dtype=np.int64),
                               (np.flatnonzero(visible), index[visible])),
                              shape=(len(gene_ids), len(symbols)))
    aligned = (counts@matrix).tocsr()
    totals = np.asarray(counts.sum(axis=1)).ravel()
    mapped = np.asarray(aligned.sum(axis=1)).ravel()
    if np.any(totals <= 0) or np.any(mapped <= 0):
        raise ValueError('Every well needs positive original and mapped RNA')
    np.testing.assert_array_equal(mapped, np.asarray(counts[:,visible].sum(axis=1)).ravel())
    return aligned, symbols, {'source_gene_to_feature':index, 'source_gene_ids':gene_ids,
        'visible_mask':visible, 'mapped_library_fraction_per_well':mapped/totals,
        'ambiguous_gene_ids':[str(g) for g in gene_ids if len(inverse.get(g.split('.')[0],set())) > 1],
        'policy':'Exact publisher Ensembl IDs after version removal; exactly one native symbol; sum counts for shared symbol; no target labels'}


def aggregate_visible_counts(counts, gene_ids, vocabulary):
    if list(gene_ids) != vocabulary['source_gene_ids'].tolist():
        raise ValueError('Representation and count source gene axes differ')
    index = vocabulary['source_gene_to_feature']
    if index.shape != (len(gene_ids),) or not np.issubdtype(index.dtype,np.integer):
        raise ValueError('Exact integer source-to-native feature mapping required')
    visible = index >= 0
    if (not np.array_equal(visible,vocabulary['visible_mask']) or not visible.any()
            or np.any(index[visible] >= len(vocabulary['symbols']))
            or set(index[visible]) != set(range(len(vocabulary['symbols'])))):
        raise ValueError('Complete native symbol map and visible mask required')
    matrix = sparse.csr_matrix((np.ones(visible.sum(),dtype=np.int64),
        (np.flatnonzero(visible),index[visible])),shape=(len(gene_ids),len(vocabulary['symbols'])))
    return (sparse.csr_matrix(counts)@matrix).tocsr()


def load_representation_cache(directory, protocol_sha256, expected_cell_ids):
    directory = Path(directory)
    config = json.loads((directory/'config.json').read_text())
    done = json.loads((directory/'completed.json').read_text())
    status = json.loads(Path(f"logs/job-{done['job_id']}-status.json").read_text())
    if (status['exit_code'] != 0 or status['source_commit'] != done['commit']
            or config['commit'] != done['commit'] or config['job_id'] != done['job_id']
            or done['config_sha256'] != sha256_file(directory/'config.json')
            or config['protocol_sha256'] != protocol_sha256):
        raise ValueError('Independent successful exact representation cache required')
    expected = {'embeddings.npz','celseq2/vocabulary.npz','sortseq/vocabulary.npz','loading.json'}
    if config.get('save_native_inputs'):expected.add('native_inputs.npz')
    if set(done['artifacts']) != expected:
        raise ValueError('Exact native representation artifacts required')
    for name, asset in done['artifacts'].items():
        path = directory/name
        if path.stat().st_size != asset['size'] or sha256_file(path) != asset['sha256']:
            raise ValueError('Representation artifact integrity failed')
    with np.load(directory/'embeddings.npz', allow_pickle=False) as values:
        arrays = {k:values[k] for k in values.files}
    if (arrays['cell_ids'].tolist() != list(expected_cell_ids)
            or arrays['embeddings'].shape[0] != len(expected_cell_ids)
            or not np.isfinite(arrays['embeddings']).all()
            or not np.isfinite(arrays['pooled_embeddings']).all()
            or len(set(arrays['pooled_ids'])) != len(arrays['pooled_ids'])
            or len(arrays['pooled_embeddings']) != len(arrays['pooled_ids'])):
        raise ValueError('Exact complete sample/reference embedding axes required')
    vocabularies = {}
    for tech in ('celseq2','sortseq'):
        with np.load(directory/tech/'vocabulary.npz', allow_pickle=False) as values:
            vocabularies[tech] = {k:values[k] for k in values.files}
    return arrays, vocabularies, config, done
