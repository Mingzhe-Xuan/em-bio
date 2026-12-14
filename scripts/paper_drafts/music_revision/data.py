"""Verify saved evidence and format publication tables without changing scores."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import tarfile
import zipfile

DATASETS = ('gse220605', 'baron', 'kang')
NAMES = {'gse220605': 'GSE220605', 'baron': 'Baron', 'kang': 'Kang'}
LABELS = {'music': 'MuSiC', 'music2-t': 'MuSiC2-T'}
PACKAGE_SHA = 'a4b4e9e2734abdbc9a5ee41dfe90499bf4fc3eab698def262f493edd5618f087'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def tsv(raw):
    return list(csv.DictReader(io.StringIO(raw.decode()), delimiter='\t'))


def encode_tsv(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode()


def retain(value):
    if isinstance(value, list):
        return [retain(x) for x in value if not (isinstance(x, dict) and x.get('dataset') == 'cellbench')]
    if isinstance(value, dict):
        return {k: retain(v) for k, v in value.items() if 'cellbench' not in k.lower()}
    return value


def load_inputs(assets, music):
    with zipfile.ZipFile(assets) as z:
        manifest = json.loads(z.read('manifest.json'))
        for name, spec in manifest['legacy'].items():
            assert digest(z.read('legacy/' + name)) == spec['file_sha256'], name
        old_zip = z.read('original/source-data.zip')
        assert digest(old_zip) == manifest['original_archive_sha256']
        with zipfile.ZipFile(io.BytesIO(old_zip)) as old:
            exported = {name: old.read(name) for name in old.namelist()}
        legacy = {name: json.loads(z.read('legacy/' + name)) for name in manifest['legacy']}
        figures = {name: z.read('figure/' + name) for name in manifest['figures']}
        assert all(digest(figures[name]) == sha for name, sha in manifest['figures'].items())
    completed = json.loads((music / 'completed.json').read_text())
    assert completed['complete'] and completed['job_id'] == '4798'
    assert digest((music / 'completed.json').read_bytes()) == manifest['music_manifest_sha256']
    archive = (music / 'collection-results.tar.gz').read_bytes()
    assert digest(archive) == PACKAGE_SHA
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        files = {p.name: tar.extractfile(p).read() for p in tar if p.isfile()}
    normalized = (music / 'matched-efficiency-normalized.json').read_bytes()
    assert digest(normalized) == completed['artifacts']['matched-efficiency-normalized.json']['sha256']
    collection = {}
    for name in ['main-results', 'state-results', 'paired-effects', 'reference-effects',
                 'clinical-results', 'clinical-uncertainty', 'producer-audit']:
        matches = [v for k, v in files.items() if k.endswith('collection/' + name + '.json')]
        assert len(matches) == 1, (name, list(files)[:5])
        collection[name] = json.loads(matches[0])
    collection['efficiency'] = json.loads(normalized)
    return exported, legacy, figures, collection, manifest


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else None


def number(value, uncertainty=None, digits=2):
    base = f'{value:.{digits}f}'
    return base if uncertainty is None else base + rf' $\pm$ {uncertainty:.{digits}f}'


def table(caption, label, headings, rows, columns=None, size='small'):
    columns = columns or ('l' + 'r' * (len(headings) - 1))
    return ('\\begin{table}[!htb]\\centering\\' + size + '\n\\caption{' + caption +
            '}\\label{' + label + '}\n\\begin{tabular}{' + columns + '}\\toprule\n' +
            ' & '.join(headings) + '\\\\\\midrule\n' +
            '\n'.join(' & '.join(str(c) for c in row) + '\\\\' for row in rows) +
            '\n\\bottomrule\\end{tabular}\\end{table}\n')


def main_export(exported, collection, target):
    old = tsv(exported['main-results.tsv'])
    assert len(old) == 33
    new = []
    for method in LABELS:
        for dataset in DATASETS:
            record = next(x for x in collection['main-results'] if x['dataset'] == dataset and x['method'] == method)
            assert all(x['finite_folds'] == record['expected_folds'] for x in record['seeds'])
            new.append({'dataset': dataset, 'method': LABELS[method],
                        'RMSE': record['budget_RMSE_mean'], 'RMSE_x100': 100 * record['budget_RMSE_mean'],
                        'initialization_SD': record['budget_RMSE_sd'] or '',
                        'scope': 'native return' if method == 'music' else 'three inference seeds; reference-control adapter'})
    fields = list(old[0]); exported['main-results.tsv'] = encode_tsv(old + new, fields)
    order = list(dict.fromkeys(x['method'] for x in old))
    order[order.index('BayesPrism') + 1:order.index('BayesPrism') + 1] = list(LABELS.values())
    scores = {method: [float(next(x['RMSE'] for x in old + new if x['method'] == method and x['dataset'] == d)) * 100
                       for d in DATASETS] for method in order}
    for values in scores.values(): values.append(statistics.mean(values))
    ranks = [sorted(order, key=lambda m: scores[m][i])[:2] for i in range(4)]
    rows = []
    for method in order:
        errors = [None] * 4
        if method == 'MuSiC2-T':
            recs = [next(x for x in collection['main-results'] if x['dataset'] == d and x['method'] == 'music2-t') for d in DATASETS]
            seeds = [x['seed'] for x in recs[0]['seeds']]
            means = [statistics.mean(next(v['budget_RMSE'] for v in r['seeds'] if v['seed'] == s) for r in recs) for s in seeds]
            errors = [100 * r['budget_RMSE_sd'] for r in recs] + [100 * sd(means)]
        cells = []
        for i, value in enumerate(scores[method]):
            value = number(value, errors[i])
            if method == ranks[i][0]: value = '\\textbf{' + value + '}'
            if method == ranks[i][1]: value = '\\underline{' + value + '}'
            cells.append(value)
        rows.append([method] + cells)
    caption = (r'Main benchmark comparison. Absolute RMSE (\%); smaller is better. Avg. is the unweighted arithmetic mean of the three dataset errors, computed before rounding. Bold and underline mark the best and second-best estimates in each column. GSE220605 uses calibrated nominal cell fractions; Baron and Kang use selected-panel RNA contributions. MuSiC2-T uses the reference-control adapter in \appref{app:fm}; its mean $\pm$ sample SD covers three inference seeds, with Avg. formed within each seed.')
    rendered = table(caption, 'tab:main', ['Method', 'GSE220605', 'Baron', 'Kang', 'Avg.'], rows, size='footnotesize')
    rendered = rendered.replace(r'\centering\footnotesize', r'\centering\footnotesize\setlength{\tabcolsep}{4pt}')
    (target / 'tables/main.tex').write_text(rendered, encoding='utf-8')


def primary(rows):
    return [r for r in rows if r.get('primary') and r.get('eligible')]


def clinical_exports(exported, legacy, collection, target):
    islet = primary(legacy['dssc-applications-DSSC-pancreas-core.json'])
    blood = primary(json.loads(exported['applications-DSSC-blood-full.json']))
    islet_pairs = [x for x in legacy['dssc-islet-paired-correlations.json'] if x['reference_scope'] == 'core']
    blood_pairs = json.loads(exported['blood-refit-bootstrap.json'])['comparisons']
    for suffix, label in [('default', 'BLEND default'), ('emmap', 'BLEND EM-MAP')]:
        # Legacy author-output names differ from the compact display names.
        for destination, source in [(islet, legacy['blend-islet-' + suffix + '.json']),
                                    (blood, legacy['blend-blood-' + suffix + '.json'])]:
            selected = [x for x in primary(source) if x['method'].lower().startswith('blend') and
                        (('emmap' in x['method'].lower()) == (suffix == 'emmap'))]
            assert selected, (label, list({x['method'] for x in source}))
            destination.extend([{**x, 'method': label} for x in selected])
        for destination, source in [(islet_pairs, legacy['blend-paired-islet-' + suffix + '.json']),
                                    (blood_pairs, legacy['blend-paired-blood-' + suffix + '.json']['comparisons'])]:
            selected = [x for x in source if x['control'].lower().startswith('blend') and
                        (('emmap' in x['control'].lower()) == (suffix == 'emmap')) and x.get('reference_scope', 'core') == 'core']
            assert len(selected) == 1
            destination.append({**selected[0], 'control': label})
    for record in collection['clinical-results']:
        label = LABELS[record['method']]
        if record['method'] == 'music2-t': label += f" (s{record['seed'] - 20261213})"
        destination = blood if record['case'] == 'blood-full' else (islet if record['case'] == 'pancreas-core' else None)
        if destination is not None:
            selected = [x for x in primary(record['primary']) if x['method'].lower().startswith('music')]
            destination.extend([{**x, 'method': label} for x in selected])
    for record in collection['clinical-uncertainty']:
        label = LABELS[record['method']]
        if record['method'] == 'music2-t': label += f" (s{record['seed'] - 20261213})"
        for destination, source in [(islet_pairs, record['islet']), (blood_pairs, record['blood']['comparisons'])]:
            chosen = [x for x in source if x['control'].lower().startswith('music') and x.get('reference_scope', 'core') == 'core']
            assert len(chosen) == 1
            destination.append({**chosen[0], 'control': label})
    aliases = {'DSSC-paper-pcc': 'DSSC'}
    keep = ['GPGA', 'count-pooled', 'NNLS-multi', 'EMixed-RNA', 'DSSC-paper-pcc', 'BLEND default', 'BLEND EM-MAP',
            'MuSiC', 'MuSiC2-T (s1)', 'MuSiC2-T (s2)', 'MuSiC2-T (s3)']
    # Islet table presents all available main-table statistical methods on the same endpoint.
    rows = []
    for name in [x for x in keep if x not in ['count-pooled', 'NNLS-multi']]:
        r = next(x for x in islet if x['method'] == name)
        pair = next((x for x in islet_pairs if x['control'] == name), None)
        rho = f"{r['spearman']['r']:.3f}"; adj = f"{r['adjusted_spearman']['r']:.3f}"
        delta = '--' if pair is None else f"{pair['rho_difference_GPGA_minus_control']:.3f}"
        interval = '--' if pair is None else '[{:.3f}, {:.3f}]'.format(*pair['interval'])
        rows.append([aliases.get(name, name), rho, adj, delta, interval])
    caption = (r'Islet primary-setting comparison on the same 77 phenotyped donors, six-type reference and 1,000-gene panel. Adjusted $\rho$ uses age, BMI and sex. $\Delta\rho$ is GPGA minus comparator; intervals are paired 95\% subject-bootstrap intervals from 2,000 resamples. MuSiC2-T seeds s1--s3 are 20261214--20261216 and describe repeated inference on the same donors. All rows estimate selected-panel RNA contributions.')
    (target / 'tables/islet-comparison.tex').write_text(table(caption, 'tab:islet-comparison', ['Method', r'$\rho$', r'Adjusted $\rho$', r'$\Delta\rho$', r'95\% interval'], rows, size='footnotesize'), encoding='utf-8')
    output = []
    for i, (endpoint, short) in enumerate([('NK cells', 'NK'), ('T cells', 'total T'), ('T cells CD8', 'CD8 T')]):
        rows = []
        for name in keep:
            r = next(x for x in blood if x['method'] == name and x['endpoint'] == endpoint)
            age = r['OOF_flow_age']
            rows.append([aliases.get(name, name), f"{age['r']:.3f}", f"{age['q_three_primary_endpoints']:.4f}",
                         f"{r['independent_flow_concordance']['r']:.3f}"])
        caption = (f'Blood {short} primary endpoint on 156 held-out donors. Pearson $r$ and BH $q$ refer to the predicted-flow age association; concordance is the predicted-versus-measured flow correlation. MuSiC2-T inference seeds use the same donors and readout folds.')
        output.append(table(caption, 'tab:blood-' + str(i * 9), ['Method', 'Age $r$', '$q$', 'Concordance'], rows))
    output.append('DSSC summarizes the identical paper-PCC, code-PCC and corresponding strict-return aliases; every alias remains in the source data.\n')
    (target / 'tables/clinical.tex').write_text('\n'.join(output), encoding='utf-8')
    rows = []
    for name in keep[1:] + ['training-mean']:
        r = next(x for x in blood_pairs if x['control'] == name)
        rows.append([aliases.get(name, name), f"{r['MSE_difference_first_minus_second']:.6f}",
                     '[{:.6f}, {:.6f}]'.format(*r['interval'])])
    caption = (r'Blood paired GPGA-minus-comparator MSE differences across all eight flow targets. Intervals use 2,000 subject-bootstrap resamples with standardization and the ridge readout refitted in every resample. RNA features and original outer folds are fixed. MuSiC2-T seeds are reported separately.')
    (target / 'tables/clinical-paired.tex').write_text(table(caption, 'tab:blood-refit', ['Comparator', r'$\Delta$MSE', r'95\% interval'], rows), encoding='utf-8')
    return {'islet': islet, 'blood': blood, 'islet_paired': islet_pairs, 'blood_paired': blood_pairs}


def write_tables(exported, legacy, collection, target):
    main_export(exported, collection, target)
    clinical = clinical_exports(exported, legacy, collection, target)
    timing = retain(collection['efficiency'])
    rows = [[NAMES[r['dataset']] + ' / ' + LABELS.get(r['method'], r['method']),
             number(r['cold_mean_seconds'], r['cold_sd_seconds'], 4),
             number(r['warm_mean_seconds'], r['warm_sd_seconds'], 4), f"{r['cold_peak_RSS_MiB']:.2f}"] for r in timing]
    caption = (r'Matched full timing and memory from one exclusive CPU allocation. Cold: three fresh processes; conditional batch: five refits. Mean $\pm$ SD in seconds. RSS is cold sampled peak process-tree MiB. Native preprocessing, selection and output mapping follow \appref{app:cost}.')
    (target / 'tables/cost.tex').write_text(table(caption, 'tab:cost', ['Dataset / method', 'Cold s', 'Batch s', 'RSS MiB'], rows, size='footnotesize'), encoding='utf-8')
    path = target / 'tables/state-areas.tex'
    text = path.read_text()
    text = '\n'.join(line for line in text.splitlines() if line.strip() and not line.startswith('MuSiC')) + '\n'
    extra = []
    for record in collection['state-results']:
        areas = [s['area'] for s in record['seeds']]
        name = LABELS[record['method']] + (' (known)' if record['design'] == 'native-conditions' else '')
        extra.append([name, number(statistics.mean(x['MSE_area'] for x in areas), sd([x['MSE_area'] for x in areas]), 6),
                      number(statistics.mean(x['L1_drift_area'] for x in areas), sd([x['L1_drift_area'] for x in areas]), 6), '200/200'])
    text = text.replace('Qualified', 'Finite').replace(r'\bottomrule', '\n'.join(' & '.join(x) + r'\\' for x in extra) + '\n\\bottomrule')
    caption = ('Complete measured-state summary. Areas are trapezoid integrals over strength $[0,1]$. MSE and $L_1$ distances are unscaled absolute quantities. All rows retain eight donors and 200 queries. MuSiC2-T reports mean $\\pm$ sample SD over three inference seeds. The known-condition row uses measured control/case labels; the other MuSiC2-T row uses source-derived controls.')
    text = re.sub(r'\\caption\{.*?\}\\label', lambda _: '\\caption{' + caption + '}\\label', text, count=1)
    text = text.replace(r'\centering\small', r'\centering\footnotesize\setlength{\tabcolsep}{4pt}')
    path.write_text(text, encoding='utf-8')
    rows = []
    for r in retain(collection['paired-effects']):
        assert r['complete'] and r['stochastic_losses_averaged_not_predictions']
        interval = [100 * x for x in r['sensitivity']['delta_RMSE_quantiles']]
        rows.append([NAMES[r['dataset']], LABELS[r['method']], f"{100*r['delta_RMSE']:.3f}", '[{:.3f}, {:.3f}]'.format(*interval)])
    caption = (r'Paired main-task error sensitivity. $\Delta$RMSE is GPGA minus comparator in percentage points. The 2.5--97.5 percentiles describe 2,000 cluster-weight resamples conditional on saved predictions, reference fits and calibration. Clusters retain the original donor or physical-composition weights. MuSiC2-T seed losses are averaged before resampling.')
    (target / 'tables/music-paired.tex').write_text(table(caption, 'tab:music-paired', ['Dataset', 'Comparator', r'$\Delta$RMSE', 'Weight-sensitivity range'], rows), encoding='utf-8')
    for name, value in collection.items():
        if name == 'producer-audit':
            value = [r for r in value if r.get('dataset') in DATASETS or r.get('kind') == 'clinical']
            # Public exports use stable producer IDs and hashes, without server paths.
            value = [{k: v for k, v in r.items() if k != 'output'} for r in value]
        value = retain(value)
        raw = (json.dumps(value, indent=2) + '\n').encode()
        assert b'cellbench' not in raw.lower(), name
        exported['music-' + name + '.json'] = raw
    exported['clinical-comparisons.json'] = (json.dumps(clinical, indent=2) + '\n').encode()
    return exported
