"""Check numerical continuity and consistent baseline coverage."""
import ast
import csv
import io
import re
import statistics
import zipfile
from .data import DATASETS, tsv, LABELS, PRIMARY_SEED, NAMES


def check(folder, exported, original, collection):
    from check_iclr_revision import expand
    text = expand(folder)
    assert 'cellbench' not in (text + (folder / 'references.bib').read_text()).lower()
    rows = tsv(exported['main-results.tsv']); before = tsv(original['main-results.tsv'])
    assert len(rows) == 39 and len(before) == 33
    for row in before:
        assert row in rows
    table = (folder / 'tables/main.tex').read_text()
    assert len(re.findall(r'^MuSiC(?:2)? &', table, re.M)) == 2
    assert r'\pm' not in table and 'seed' not in table and 'adapter' not in table
    assert r'\centering\small' in table
    assert 'Method & ' + ' & '.join(NAMES[d] for d in DATASETS) + ' & Avg.' in table
    for method,label in LABELS.items():
        for dataset in DATASETS:
            record=next(r for r in collection['main-results'] if r['method']==method and r['dataset']==dataset)
            run=next(r for r in record['seeds'] if r['seed']==PRIMARY_SEED)
            shown=next(r for r in rows if r['method']==label and r['dataset']==dataset)
            assert float(shown['RMSE'])==run['budget_RMSE'] and shown['initialization_SD']==''
    methods = list(dict.fromkeys(r['method'] for r in rows))
    values = {m: [float(next(r['RMSE'] for r in rows if r['method'] == m and r['dataset'] == d))*100 for d in DATASETS] for m in methods}
    for v in values.values(): v.append(statistics.mean(v))
    parsed = {}
    for line in table.splitlines():
        if ' & ' not in line or not line.endswith(r'\\'): continue
        name, *cells = line[:-2].split(' & ')
        if name == 'Method': continue
        parsed[name] = cells
        assert len(cells) == 4
        for cell, expected in zip(cells, values[name]):
            assert re.search(r'\d+\.\d{2}', cell).group() == f'{expected:.2f}', (name, cell, expected)
    assert set(parsed) == set(methods)
    for i in range(4):
        order = sorted(methods, key=lambda m: values[m][i])
        assert [m for m in methods if r'\textbf{' in parsed[m][i]] == [order[0]]
        assert [m for m in methods if r'\underline{' in parsed[m][i]] == [order[1]]
    for name in ['main', 'cost', 'state-areas', 'clinical', 'clinical-paired', 'islet-comparison', 'music-paired', 'budgets']:
        content = (folder / 'tables' / (name + '.tex')).read_text()
        assert 'MuSiC' in content and 'MuSiC2' in content, name
    assert 'MuSiC2-T' not in text and not re.search(r'MuSiC2.*\(s[123]\)',text)
    for name in ['clinical', 'clinical-paired', 'islet-comparison']:
        content=(folder/'tables'/(name+'.tex')).read_text()
        expected=3 if name=='clinical' else 1
        assert len(re.findall(r'^MuSiC2 &',content,re.M))==expected
    # No changed estimand or omitted old rows in the saved-prediction diagnostics.
    for name in original:
        if name in ['main-results.tsv', 'per-type-errors.tsv', 'prediction-scatter.tsv']:
            old = tsv(original[name]); new = tsv(exported[name])
            assert all(r in new for r in old), name
        else:
            assert original[name] == exported[name], name
    for name, raw in exported.items():
        assert b'cellbench' not in raw.lower(), name
    assert not re.search(r'\\\\(?:appref|figref)\{', text)
    labels = re.findall(r'\\label\{([^}]+)\}', text)
    assert len(labels) == len(set(labels))
    refs = re.findall(r'\\(?:appref|figref|tabref|eqref|ref)\{([^}]+)\}', text)
    refs = [r for r in refs if not r.startswith('#')]
    assert set(refs) <= set(labels), set(refs) - set(labels)
    citations = {key.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', text) for key in group.split(',')}
    bibliography = set(re.findall(r'@\w+\{([^,]+),', (folder / 'references.bib').read_text()))
    assert citations <= bibliography
    assert r'trim=0bp 82bp 0bp 0bp' in text and r'trim=0bp 44bp 0bp 0bp' in text
    print('MUSIC_39_SCORES_13_MEANS_RANKS_PRIMARY_SEED_OLD_DATA_LINKS_CITATIONS_PASS', flush=True)
    return {'method_dataset_entries': len(rows), 'methods': len(methods), 'original_scores_preserved': len(before),
            'labels': len(labels), 'citations': len(citations), 'estimators_refitted': False}
