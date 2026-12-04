"""Verified CellBench cache and amount/whole-composition-separated RNA tasks."""

import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse

from .download import sha256_file
from .cellbench import COMPONENTS


SOURCE_COMPOSITIONS = {
    '1': [0.33, 0.33, 0.33], '2': [0.33, 0.33, 0.33],
    '3': [0, 1, 0], '4': [1, 0, 0], '5': [0, 0, 1],
    '6': [0.16, 0.68, 0.16], '7': [0.68, 0.16, 0.16], '8': [0.16, 0.16, 0.68],
}


def load_cellbench_cache(directory, expected_config_sha256):
    directory = Path(directory)
    config = json.loads((directory/'config.json').read_text())
    done = json.loads((directory/'completed.json').read_text())
    status = json.loads(Path(f"logs/job-{done['job_id']}-status.json").read_text())
    if (status['exit_code'] != 0 or status['source_commit'] != done['commit']
            or done['commit'] != config['commit'] or done['job_id'] != config['job_id']
            or done['config_sha256'] != sha256_file(directory/'config.json')
            or done['config_sha256'] != expected_config_sha256):
        raise ValueError('Independent successful exact CellBench cache required')
    expected = {f'{tech}/{name}' for tech in ('celseq2','sortseq')
                for name in ('counts.npz','axes.npz','metadata.jsonl.gz','audit.json')}
    if set(done['artifacts']) != expected:
        raise ValueError('Exact CellBench cache artifact set required')
    for name, asset in done['artifacts'].items():
        path = directory/name
        if path.stat().st_size != asset['size'] or sha256_file(path) != asset['sha256']:
            raise ValueError('CellBench cached artifact integrity failed')
    output = {}
    for tech in ('celseq2','sortseq'):
        folder = directory/tech; counts = sparse.load_npz(folder/'counts.npz').tocsr()
        with np.load(folder/'axes.npz', allow_pickle=False) as values:
            axes = {key:values[key] for key in values.files}
        with gzip.open(folder/'metadata.jsonl.gz','rt',encoding='utf-8') as handle:
            records = [json.loads(line) for line in handle]
        audit = json.loads((folder/'audit.json').read_text())
        if (counts.shape != (len(axes['cell_ids']),len(axes['gene_ids']))
                or len(records) != counts.shape[0]
                or [r['cell_id'] for r in records] != axes['cell_ids'].tolist()
                or len(set(axes['cell_ids'])) != counts.shape[0]
                or len(set(axes['gene_ids'])) != counts.shape[1]
                or audit['fraction_component_order'] != list(COMPONENTS)
                or axes['fractions'].shape != (counts.shape[0],3)
                or not np.isfinite(counts.data).all() or np.any(counts.data < 0)
                or np.any(counts.data != np.rint(counts.data))):
            raise ValueError('Exact raw count, metadata and source fraction axes required')
        human = np.asarray([re.fullmatch(r'ENSG\d+(\.\d+)?', x) is not None for x in axes['gene_ids']])
        if not human.any() or np.any(np.asarray(counts[:,human].sum(axis=1)).ravel() <= 0):
            raise ValueError('Positive exact human-library counts required')
        output[tech] = {'counts':counts[:,human], 'gene_ids':axes['gene_ids'][human],
                        'fractions':axes['fractions'], 'records':records, 'audit':audit}
    return output, config, done


def split_cellbench_records(records, raw_fractions, held_amount, requirements):
    raw = np.asarray(raw_fractions, dtype=float)
    if (raw.shape != (len(records),3) or not np.isfinite(raw).all()
            or len({r['cell_id'] for r in records}) != len(records)
            or held_amount not in (3.75,7.5,15,30)):
        raise ValueError('Complete unique CellBench annotations and supported held amount required')
    amounts, mixes, nominal, pure = [], [], [], []
    for i, record in enumerate(records):
        meta = record['source_metadata']; mix = str(meta['mix']); amount = float(meta['mRNA_amount'])
        if (mix not in SOURCE_COMPOSITIONS or amount not in (3.75,7.5,15,30)
                or not np.allclose(raw[i],SOURCE_COMPOSITIONS[mix],rtol=0,atol=1e-12)
                or not np.allclose(raw[i],[float(meta[k+'_prop']) for k in COMPONENTS],rtol=0,atol=1e-12)
                or meta['cell_name'] != record['cell_id']):
            raise ValueError('Original mixture/amount/sample annotations must agree exactly')
        amounts.append(amount); mixes.append(mix)
        nominal.append([1/3]*3 if mix in ('1','2') else raw[i].tolist())
        pure.append(int(np.argmax(raw[i])) if mix in ('3','4','5') else -1)
    amounts, mixes, nominal, pure = np.asarray(amounts), np.asarray(mixes), np.asarray(nominal), np.asarray(pure)
    other = amounts != held_amount
    roles = {'reference':np.flatnonzero(other & (pure >= 0)),
             'inner_calibration':np.flatnonzero(other & (mixes == '1')),
             'validation':np.flatnonzero(other & (mixes == '2')),
             'evaluation':np.flatnonzero((~other) & np.isin(mixes,['6','7','8']))}
    eligible = (all(np.sum(pure[roles['reference']] == k) >= requirements['minimum_reference_per_component'] for k in range(3))
                and len(roles['inner_calibration']) >= requirements['minimum_inner_calibration']
                and len(roles['validation']) >= requirements['minimum_validation']
                and all(np.sum(mixes[roles['evaluation']] == m) >= requirements['minimum_evaluation_per_composition'] for m in ('6','7','8')))
    roles['final_calibration'] = np.sort(np.concatenate([roles['inner_calibration'],roles['validation']]))
    return {'roles':roles, 'nominal_fractions':nominal, 'pure_components':pure, 'mix_ids':mixes,
            'amounts_pg':amounts, 'eligible':bool(eligible),
            'scope':'Technical wells; only verified 0.33 equal mixtures assigned nominal 1/3; no independent biological replication'}


def reference_profiles(counts, reference_rows, pure_components, pseudocount):
    if not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError('Positive training-only pseudocount required')
    reference_rows = np.asarray(reference_rows, dtype=int)
    columns = []
    for k in range(3):
        rows = reference_rows[np.asarray(pure_components)[reference_rows] == k]
        if rows.size == 0:
            raise ValueError('Every component needs a pure training reference')
        values = np.asarray(counts[rows].sum(axis=0)).ravel().astype(float) + pseudocount
        columns.append(values / values.sum())
    return np.column_stack(columns)


def reference_validation_split(reference_rows, pure_components, cell_ids, fraction):
    """Reserve labeled pure references for inner validation without touching outer wells."""
    rows=np.asarray(reference_rows,dtype=int);components=np.asarray(pure_components);ids=np.asarray(cell_ids,dtype=str)
    if (rows.ndim!=1 or len(set(rows))!=len(rows) or np.any(rows<0) or np.any(rows>=len(ids))
            or len(components)!=len(ids) or len(set(ids))!=len(ids) or not 0<fraction<1):
        raise ValueError('Exact reference rows and positive inner validation fraction required')
    training=[];validation=[]
    for k in range(3):
        selected=rows[components[rows]==k]
        if len(selected)<4:raise ValueError('Every source needs at least three inner training and one validation pure well')
        ordered=sorted(selected,key=lambda i:hashlib.sha256(('cellbench-pure-validation-v1:'+ids[i]).encode()).digest())
        n=min(len(ordered)-3,max(1,int(np.ceil(len(ordered)*fraction))))
        validation.extend(ordered[:n]);training.extend(ordered[n:])
    if len(training)+len(validation)!=len(rows):raise ValueError('Only verified pure source references may be split')
    return np.asarray(sorted(training),dtype=int),np.asarray(sorted(validation),dtype=int)
