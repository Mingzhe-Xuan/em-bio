"""Check numerical continuity and consistent baseline coverage."""
import ast
import csv
import io
import re
import statistics
import zipfile
from .data import DATASETS, tsv, LABELS


def check(folder, exported, original, collection):
    from check_iclr_revision import expand
    text = expand(folder)
    assert 'cellbench' not in (text + (folder / 'references.bib').read_text()).lower()
    rows = tsv(exported['main-results.tsv']); before = tsv(original['main-results.tsv'])
    assert len(rows) == 39 and len(before) == 33
    for row in before:
        assert row in rows
    table = (folder / 'tables/main.tex').read_text()
    assert len(re.findall(r'^MuSiC(?:2-T)? &', table, re.M)) == 2
    assert '5.69 $\\pm$ 0.27' in table and '4.68 $\\pm$ 0.78' in table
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
        assert 'MuSiC' in content and 'MuSiC2-T' in content, name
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
    print('MUSIC_39_SCORES_13_MEANS_RANKS_SEED_SD_OLD_DATA_LINKS_CITATIONS_PASS', flush=True)
    return {'method_dataset_entries': len(rows), 'methods': len(methods), 'original_scores_preserved': len(before),
            'labels': len(labels), 'citations': len(citations), 'estimators_refitted': False}
