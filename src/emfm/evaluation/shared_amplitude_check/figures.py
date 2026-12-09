"""Direct diagnostic plots, with all donors and no external-method rankings."""
import csv
import json
from pathlib import Path
import numpy as np


def plot(output, settings):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    output = Path(output)
    with (output/'group-response.tsv').open() as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    for field, name, title in [('centered_group_log2_response', 'program-response', 'Type-centered measured program response'),
                               ('interaction_log2', 'program-type-interaction', 'Departure from a shared program amplitude')]:
        values = [abs(float(r[field])) for r in rows if r['half'] == 'full']
        vmax = max(values+[1e-8])
        fig, axes = plt.subplots(4, 2, figsize=(13, 13), layout='constrained')
        for ax, donor in zip(axes.flat, settings['donors']):
            a = np.full((4, 6), np.nan)
            for r in rows:
                if r['donor'] == donor and r['half'] == 'full':
                    a[int(r['program']), settings['types'].index(r['type'])] = float(r[field])
            im = ax.imshow(a, vmin=-vmax, vmax=vmax, cmap='RdBu_r', aspect='auto')
            ax.set_xticks(range(6), ['B', 'CD14 mono', 'CD4 T', 'CD8 T', 'FCGR3A mono', 'NK'], rotation=25, ha='right')
            ax.set_yticks(range(4), ['P0', 'P1', 'P2', 'P3']); ax.set_title('Held-out donor '+donor)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.65, label='log2 response')
        fig.suptitle(title+'\nProgram numbers belong to each fold; eight biological donors')
        for ext in ['png', 'svg']:fig.savefig(output/(name+'.'+ext), dpi=150)
        plt.close(fig)
    calibration = json.loads((output/'calibration.json').read_text())
    if len(calibration) == 24:
        keys = ['within_program', 'program_type_interaction', 'total']
        a = np.array([[next(r['observed']/max(r['null_q95'], 1e-12) for r in calibration
                            if r['donor'] == donor and r['component'] == key) for key in keys]
                      for donor in settings['donors']])
        fig, ax = plt.subplots(figsize=(9, 6), layout='constrained')
        display = np.maximum(a, 1e-6)
        im = ax.imshow(display, aspect='auto', cmap='YlOrRd',
                       norm=LogNorm(vmin=min(1., display.min()), vmax=max(1.001, display.max())))
        ax.set_xticks(range(3), ['Within program', 'Program x type', 'Total'])
        ax.set_yticks(range(8), settings['donors'])
        for i in range(8):
            for j in range(3):ax.text(j, i, f'{a[i,j]:.2f}', ha='center', va='center')
        ax.set_title('Observed deviance / conditional-count null 95th percentile\nCalibration assumes independent counts; not a population test')
        fig.colorbar(im, ax=ax, label='Ratio (>1 indicates excess lack of fit)')
        for ext in ['png', 'svg']:fig.savefig(output/('conditional-calibration.'+ext), dpi=150)
        plt.close(fig)
    with (output/'cross-half-statistics.tsv').open() as stream:
        cross = list(csv.DictReader(stream, delimiter='\t'))
    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    for i, (key, label) in enumerate([('shared_cross_energy', 'Shared program'),
                                    ('interaction_cross_energy', 'Program x type departure'),
                                    ('within_cross_energy', 'Within-program departure')]):
        a = [next(float(r[key]) for r in cross if r['donor'] == donor
                  and float(r['pseudocount']) == settings['pseudocount']) for donor in settings['donors']]
        ax.bar(np.arange(8)+(i-1)*.25, a, width=.25, label=label)
    ax.axhline(0, color='black', linewidth=.7)
    ax.set_xticks(range(8), settings['donors']); ax.set_ylabel('Cross-half log2-response product')
    ax.set_title('Response reproduced in disjoint cell halves\nDescriptive decomposition; negative estimates are retained')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    for ext in ['png', 'svg']:fig.savefig(output/('split-half-reproducibility.'+ext), dpi=150)
    plt.close(fig)
