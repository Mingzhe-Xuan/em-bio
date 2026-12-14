"""Extend existing comparison figures from saved evidence under Slurm."""
import json
import os
import statistics
from .data import DATASETS, LABELS as MUSIC_LABELS, NAMES, retain, tsv, encode_tsv


def render(exported, collection, output, *, efficiency_only=False):
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('EMFM_JOB_SOURCE_COMMIT')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from figures import COLORS, LABELS as ORIGINAL_LABELS
    labels = {**ORIGINAL_LABELS, **MUSIC_LABELS}
    colors = COLORS + ['#27633c', '#b83969', '#784e24', '#476c80']
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.6,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.linewidth': .6})
    changed = []
    def save(fig, name):
        for extension in ['pdf', 'svg']:
            fig.savefig(output / (name + '.' + extension), bbox_inches='tight', pad_inches=.04)
        plt.close(fig); changed.append(name)

    timing = retain(collection['efficiency'])
    methods = ['GPGA', 'DSSC', 'music', 'music2-t']
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.55))
    for j, method in enumerate(methods):
        records = [next(r for r in timing if r['dataset'] == d and r['method'] == method) for d in DATASETS]
        for ax, mode in zip(axes, ['cold', 'warm']):
            ax.bar(np.arange(3) + (j - 1.5) * .19,
                   [r[mode + '_mean_seconds'] for r in records], width=.18,
                   yerr=[r[mode + '_sd_seconds'] for r in records],
                   label=labels.get(method, method), color=[colors[0], colors[1], colors[9], colors[10]][j],
                   error_kw={'lw': .7, 'capsize': 1.4})
    for i, ax in enumerate(axes):
        ax.set(yscale='log', ylabel='Time (s)')
        ax.set_xticks(range(3), [NAMES[d] for d in DATASETS])
        ax.set_title(['a  Cold pipeline', 'b  Conditional batch'][i], loc='left')
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, -.015))
    fig.tight_layout(pad=.6, w_pad=1.2, rect=(0, .13, 1, 1)); save(fig, 'efficiency')
    if efficiency_only:
        return changed

    state = json.loads(exported['state-curves.json']); donor = json.loads(exported['state-donor-curves.json'])
    for record in collection['state-results']:
        if record['design'] != 'cohort': continue
        method = record['method']
        for destination, key in [(state, 'curves'), (donor, 'donor_curves')]:
            groups = {}
            for seed in record['seeds']:
                assert seed['complete']
                for row in seed[key]:
                    groups.setdefault((row.get('donor'), row['strength']), []).append(row)
            for rows in groups.values():
                result = {**rows[0], 'method': method}
                result.update({key: statistics.mean(r[key] for r in rows) for key in ['MSE', 'L1_drift', 'excess_MSE']})
                destination.append(result)
    exported['state-comparison-curves.json'] = json.dumps(state, indent=2).encode()
    exported['state-comparison-donor-curves.json'] = json.dumps(donor, indent=2).encode()
    methods = ['shared_count4', 'DSSC-paper-pcc', 'raw_free', 'shared_count_random4', 'emixed-rna',
               'dwls-author-python', 'rna-sieve', 'blend-default-full-rna', 'blend-emmap-full-rna', 'music', 'music2-t']
    palette = {m: colors[i] for i, m in enumerate(methods)}
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.95))
    for method in methods:
        rows = sorted([r for r in state if r['method'] == method], key=lambda r: r['strength'])
        assert len(rows) == 5, (method, len(rows))
        for ax, key in zip(axes, ['MSE', 'L1_drift']):
            y = [100 * np.sqrt(r[key]) if key == 'MSE' else r[key] for r in rows]
            ax.plot([r['strength'] for r in rows], y, marker='o', ms=2.3,
                    lw=1.1, ls='--' if method in methods[4:9] else '-', color=palette[method], label=labels[method])
    for ax, title, ylabel in zip(axes, ['a  Absolute error', 'b  Prediction drift'], ['RMSE (%)', r'$L_1$ drift']):
        ax.set(xlabel='State strength', ylabel=ylabel, ylim=(0, None), xticks=[0, .5, 1]); ax.set_title(title, loc='left')
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, -.005))
    fig.tight_layout(pad=.6, w_pad=1.5, rect=(0, .22, 1, 1)); save(fig, 'state')
    donors = sorted({r['donor'] for r in donor}, key=str)
    fig, axes = plt.subplots(2, 4, figsize=(5.5, 3.3), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, donors):
        for method in ['shared_count4', 'DSSC-paper-pcc', 'music', 'music2-t']:
            rows = sorted([r for r in donor if r['method'] == method and r['donor'] == name], key=lambda r: r['strength'])
            assert len(rows) == 5, (name, method)
            ax.plot([r['strength'] for r in rows], [100*np.sqrt(r['MSE']) for r in rows], '-o',
                    color=palette[method], ms=2, lw=1, label=labels[method])
        ax.set_title('Donor ' + str(name), loc='left'); ax.set(ylim=(0, None), xticks=[0, .5, 1])
    for ax in axes[:, 0]: ax.set_ylabel('RMSE (%)')
    for ax in axes[-1]: ax.set_xlabel('State strength')
    donor_max = 100*np.sqrt(max(r['MSE'] for r in donor if r['method'] in ['shared_count4', 'DSSC-paper-pcc', 'music', 'music2-t']))
    axes[0, 0].set_ylim(0, donor_max*1.08)
    assert all(ax.get_ylim()[1] > donor_max for ax in axes.flat)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(pad=.6, w_pad=.6, h_pad=.8, rect=(0, .1, 1, 1)); save(fig, 'state-donors')

    reference = tsv(exported['reference-absolute-errors.tsv'])
    for record in collection['reference-effects']:
        for scope in ['fixed_original_queries', 'whole_cohort_deletion']:
            for r in record[scope]:
                reference.append({'dataset': record['dataset'], 'method': record['method'], 'scope': scope,
                                  'omitted': r.get('omitted_reference_donor', r.get('omitted')),
                                  'RMSE': np.sqrt(r['method_MSE'][record['method']])})
    exported['reference-comparison-errors.tsv'] = encode_tsv(reference, list(reference[0]))
    for dataset in ['kang', 'baron']:
        for scope in ['fixed_original_queries', 'whole_cohort_deletion']:
            rows = [r for r in reference if r['dataset'] == dataset and r['scope'] == scope]
            methods = list(dict.fromkeys(r['method'] for r in rows)); omitted = sorted({str(r['omitted']) for r in rows})
            fig, ax = plt.subplots(figsize=(5.5, 2.4)); width = .82 / len(methods)
            for j, method in enumerate(methods):
                values = [100*float(next(r['RMSE'] for r in rows if r['method'] == method and str(r['omitted']) == name)) for name in omitted]
                ax.bar(np.arange(len(omitted)) + (j - (len(methods)-1)/2)*width, values,
                       width=width*.94, label=labels.get(method, method), color=colors[j])
            ax.set_xticks(range(len(omitted)), omitted); ax.set(xlabel='Omitted reference donor', ylabel='RMSE (%)', ylim=(0, None))
            handles, names = ax.get_legend_handles_labels()
            fig.legend(handles, names, loc='lower center', ncol=4, frameon=False)
            fig.tight_layout(pad=.6, rect=(0, .19, 1, 1)); save(fig, 'reference-' + dataset + '-' + scope)

    errors = tsv(exported['per-type-errors.tsv']); scatter = tsv(exported['prediction-scatter.tsv'])
    component_names = {(r['dataset'], r['original_component_index']): r['cell_line'] for r in tsv(exported['component-labels.tsv'])}
    for dataset in DATASETS:
        rows = [r for r in errors if r['dataset'] == dataset]
        methods = list(dict.fromkeys(r['method'] for r in rows)); types = list(dict.fromkeys(r['type'] for r in rows))
        matrix = np.array([[float(next(r['RMSE_x100'] for r in rows if r['method'] == m and r['type'] == t)) for t in types] for m in methods])
        fig, ax = plt.subplots(figsize=(5.5, .24*len(methods) + .85))
        im = ax.imshow(matrix, aspect='auto', cmap='YlGnBu', vmin=0)
        ax.set_yticks(range(len(methods)), [labels.get(m, m) for m in methods])
        ax.set_xticks(range(len(types)), [component_names.get((dataset, t), t).replace('activated_stellate', 'Stellate').replace('FCGR3A+ Monocytes', 'FCGR3A mono').replace('CD14+ Monocytes', 'CD14 mono') for t in types], rotation=25, ha='right')
        for i in range(len(methods)):
            for j in range(len(types)):
                ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center', fontsize=6.3,
                        color='white' if matrix[i,j] > .55*matrix.max() else '#243444')
        fig.colorbar(im, ax=ax, fraction=.035, pad=.025).set_label('RMSE (%)')
        fig.tight_layout(pad=.6); save(fig, 'type-' + dataset)
        for part, selected in enumerate([methods[:6], methods[6:]], 1):
            nrows = int(np.ceil(len(selected)/3))
            fig, axes = plt.subplots(nrows, 3, figsize=(5.5, 1.55*nrows), sharex=True, sharey=True, squeeze=False)
            for ax, method in zip(axes.flat, selected):
                points = [r for r in scatter if r['dataset'] == dataset and r['method'] == method]
                assert points
                ax.scatter([float(r['truth']) for r in points], [float(r['prediction']) for r in points], s=5,
                           color=colors[methods.index(method) % len(colors)], alpha=.55, edgecolors='none')
                ax.plot([0, 1], [0, 1], ':', color='.5', lw=.7)
                ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025), xticks=[0, .5, 1], yticks=[0, .5, 1])
                ax.set_title(labels.get(method, method), loc='left', fontsize=8)
            for ax in list(axes.flat)[len(selected):]: ax.set_visible(False)
            for ax in axes[-1]:
                if ax.get_visible(): ax.set_xlabel('True contribution')
            for ax in axes[:, 0]: ax.set_ylabel('Predicted')
            fig.tight_layout(pad=.6, w_pad=.8, h_pad=.9); save(fig, f'scatter-{dataset}-{part}')
    return changed
