"""Optional compact manuscript layout; the original scientific displays are retained."""
import textwrap

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator


NAMES = ['Kang', 'Baron', 'CellBench', 'GSE220605']
SHORT_NAMES = ['Kang', 'Baron', 'Cell\nBench', 'GSE\n220605']
DATA_COLORS = ['#007F86', '#C55E35', '#6D65A8', '#59666D']


def typography():
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.linewidth': .7, 'axes.spines.top': True, 'axes.spines.right': True,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'xtick.major.pad': 3, 'ytick.major.pad': 3,
        'lines.linewidth': 1.25, 'lines.markersize': 4,
    })


def panel(fig, letter, x, y):
    text = fig.text(x, y, letter, fontsize=12, fontweight='bold', va='top')
    text.set_gid('panel-' + letter)


def matrix_axes(*, height=5.05, left=.185, gap=.13, bottom=.13, row_gap=.20):
    """Equal data rectangles, with fixed gutters for ticks, legends and colorbars."""
    fig = plt.figure(figsize=(7.3, height))
    width = (.97 - left - gap) / 2
    cell_height = (.91 - bottom - row_gap) / 2
    axs = np.array([[fig.add_axes([left + c*(width+gap), bottom + (1-r)*(cell_height+row_gap),
                                  width, cell_height]) for c in range(2)] for r in range(2)])
    for r in range(2):
        for c in range(2):
            axs[r, c].set_gid('data-panel-' + 'abcd'[2*r+c])
            panel(fig, 'abcd'[2*r+c], .025 if c == 0 else left+width+gap-.065,
                  axs[r, c].get_position().y1 + .065)
    return fig, axs


def overview(base):
    fig = plt.figure(figsize=(7.3, 4.2))
    ax = fig.add_axes([.02, .025, .96, .95])
    ax.set(xlim=(0, 100), ylim=(0, 62)); ax.axis('off')
    boxes = [(1, 35, 45, 25), (54, 35, 45, 25), (1, 1, 45, 27), (54, 1, 45, 27)]
    titles = ['Reference counts', 'Source MAP-EM', 'Conditional bulk inference', 'RNA contributions']
    for label, title, (x, y, w, h) in zip('abcd', titles, boxes):
        ax.add_patch(Rectangle((x, y), w, h, facecolor='#FAFBFC', edgecolor='#87959D', lw=.7))
        ax.text(x+1.3, y+h-1.6, label, fontweight='bold', fontsize=12, va='top')
        ax.text(x+5.6, y+h-2.0, title, fontsize=9, va='top')
    for typ, x in enumerate([5, 15, 25]):
        for g in range(8):
            for d in range(3):
                value = ((g+2*d+3*typ) % 7) / 7
                ax.add_patch(Rectangle((x+2.3*d, 39+1.65*g), 2.1, 1.48,
                                       facecolor=plt.cm.Blues(.15+.75*value), lw=0))
        ax.text(x+3.3, 53.3, 'Type '+str(typ+1), ha='center', fontsize=8)
        ax.text(x+3.3, 37, 'Sources', ha='center', fontsize=7.5)
    ax.text(2.3, 45.5, 'Genes', rotation=90, va='center', fontsize=8)
    ax.text(35.5, 48.2, r'$X_{gc}$', fontsize=11)
    ax.text(35.5, 42.5, r'$E_c$', fontsize=11)
    ax.text(57, 51.3, r'$X_{g,\mathcal{C}_k}\mid T_{gk},z_g=m$', fontsize=10)
    ax.text(57, 47.4, r'$\sim\mathrm{Mult}(T_{gk},\pi_{m,\mathcal{C}_k})$', fontsize=10)
    ax.text(57, 42.8, r'E: $R_{gm}$', fontsize=9)
    ax.text(57, 38.6, r'M: $\pi_{mc},\ \omega_m$', fontsize=9)
    program_colors = ['#83B8BD', '#E1AB6A', '#A69FCB', '#DA98A4']
    for g in range(8):
        ax.add_patch(Rectangle((92, 38+1.85*g), 3.2, 1.65,
                               facecolor=program_colors[g//2], lw=0))
    ax.text(80.2, 36.6, r'Partition $\hat z_g$', ha='center', fontsize=8)
    mu = np.array([.05, .10, .12, .08, .16, .14, .20, .15])
    response = mu*np.repeat([.6, 1.5, .8, 1.3], 2); response /= response.sum()
    ax.text(4.5, 21, r'$\mu_g(u)$', fontsize=10)
    ax.text(21, 21, r'$f_g$', fontsize=10)
    ax.text(39.5, 21, r'$a_m$', fontsize=10, ha='center')
    for g in range(8):
        y = 18.8 - 1.45*g; color = program_colors[g//2]
        ax.add_patch(Rectangle((4.5, y), 57*mu[g], 1.02, facecolor=color, lw=0))
        ax.add_patch(Rectangle((21, y), 57*response[g], 1.02, facecolor=color, lw=0))
        if g % 2 == 0: ax.text(39.5, y-.4, r'$a_'+str(g//2+1)+'$', ha='center', fontsize=9)
    ax.text(4.5, 5.3, r'$\hat a_m=F_m/h_m(\hat u)$', fontsize=10)
    ax.text(4.5, 2.4, 'Within-program contrasts', fontsize=8)
    for i, (height, color) in enumerate(zip([6, 9, 4.5], ['#007F86', '#D58C35', '#6D65A8'])):
        x = 60 + 10*i
        ax.add_patch(Rectangle((x, 14), 5, height, facecolor=color, lw=0))
        ax.text(x+2.5, 12, 'T'+str(i+1), ha='center', fontsize=8)
    ax.text(57, 8.0, r'$q_k=\sum_{c\in\mathcal{C}_k}\hat u_cZ_c$', fontsize=10).set_gid('schematic-rna-share')
    ax.text(57, 2.8, r'$Z_c=\sum_m\hat a_m B_{mc}$', fontsize=9).set_gid('schematic-yield')
    for start, end in [((46, 47), (54, 47)), ((76, 35), (23, 28)), ((46, 14), (54, 14))]:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=10,
                                     color='#59666D', lw=.9))
    return fig


def accuracy(e, base):
    fig, axs = matrix_axes(height=5.0, gap=.155, row_gap=.17)
    ax = axs[0, 0]; values = np.array([r[2] for r in e['main']]); ratios = values/values[0]
    image = ax.imshow(np.log2(ratios), cmap='RdBu_r', norm=base.error_ratio_norm(), aspect='auto')
    names = [r[0].replace('Geneformer cancer frozen', 'Geneformer 104M')
             .replace('State 600M frozen', 'State 600M') for r in e['main']]
    ax.set_yticks(range(len(values)), names, fontsize=7.5)
    ax.set_xticks(range(4), SHORT_NAMES, fontsize=8)
    for y in range(len(values)):
        for x in range(4):
            ax.text(x, y, f'{ratios[y,x]:.2f}', ha='center', va='center', fontsize=7.2,
                    color='white' if np.log2(ratios[y,x]) > 2.1 else '#17212B')
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1+.012, pos.y0+.02, .012, pos.height-.04]); cax.set_gid('colorbar')
    cb = fig.colorbar(image, cax=cax); cb.set_ticks([0, 1, 2, 3])
    cb.set_label(r'$\log_2$(RMSE / CSPA)', fontsize=8, labelpad=3)
    ax = axs[0, 1]
    for name, key, mark in [('Kang', 'kang', 'o'), ('Baron', 'baron', 's')]:
        nll = np.array(e['source_prediction'][key])
        ax.plot(range(5), nll-nll[0], marker=mark, color=base.COLORS[name], label=name)
    ax.set_xticks(range(5), ['Count', 'Common\nlog', 'Type\nlog', 'Random', 'One'], fontsize=7.6)
    ax.set_ylabel('NLL/read above count groups', labelpad=4)
    ax.set_xlabel('Source partition', labelpad=3)
    ax.legend(frameon=False, loc='upper left', handlelength=1.5)
    ax.grid(axis='y', alpha=.15)
    ax = axs[1, 0]; learned = values[0]; random = np.array(e['random_range']); x = np.arange(4)
    ax.errorbar(x, random[:,1]/learned,
                yerr=[(random[:,1]-random[:,0])/learned, (random[:,2]-random[:,1])/learned],
                fmt='o', color='#84939B', capsize=3, label='Random: median, range')
    ax.scatter(x, np.ones(4), color=base.COLORS['CSPA'], marker='D', label='Learned', zorder=3)
    ax.axhline(1, color=base.COLORS['CSPA'], lw=.6, alpha=.35)
    ax.set_xticks(x, SHORT_NAMES); ax.set_ylabel('RMSE / learned-group RMSE', labelpad=4)
    ax.legend(frameon=False, loc='upper right', fontsize=7.2, handlelength=1.2)
    ax = axs[1, 1]; grid = e['capacity']; baseline = np.array(grid[0][1])
    for k, (name, mark, color) in enumerate(zip(NAMES, ['o', 's', '^', 'D'], DATA_COLORS)):
        ratios = [np.nan if r[1][k] is None else r[1][k]/baseline[k] for r in grid]
        ax.plot(range(5), ratios, marker=mark, color=color, label=name)
    ax.text(3, 1.015, '5/8', color=DATA_COLORS[2], ha='center', fontsize=7)
    ax.text(4, 1.015, '4/8', color=DATA_COLORS[2], ha='center', fontsize=7)
    ax.set_xticks(range(5), ['1', '2', '4', '8', '16'])
    ax.set_xlabel('Programs $M$'); ax.set_ylabel('RMSE / $M=1$', labelpad=4)
    ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1, .29),
              fontsize=7, handlelength=1.2, labelspacing=.25)
    return fig


def functional_label(term):
    lower = term.lower()
    if 'nonsense mediated decay' in lower:
        if 'independent' in lower: return 'NMD, EJC-independent'
        if 'enhanced' in lower: return 'NMD, EJC-enhanced'
    if 'l13a-mediated' in lower and 'ceruloplasmin' in lower:
        return 'L13a-mediated\nceruloplasmin silencing'
    return '\n'.join(textwrap.wrap(term, 34))


def biology(e, tables, base):
    source = [r for r in tables['source_response.tsv'] if r['dataset']=='kang' and r['case_id']=='101|ctrl']
    types = list(dict.fromkeys(r['type'] for r in source))
    donors = list(dict.fromkeys(r['source_donor'] for r in source)); cols = [(t, d) for t in types for d in donors]
    values = np.full((4, len(cols)), np.nan)
    for row in source: values[int(row['program']), cols.index((row['type'], row['source_donor']))] = float(row['log2_relative_allocation'])
    if not np.isfinite(values).all(): raise ValueError('Complete source grid required')
    terms = [r for r in tables['enrichment_all.tsv'] if r['dataset']=='kang' and r['case_id']=='101|ctrl']
    ranked = sorted(set(r['term'] for r in terms), key=lambda t:(min(float(r['q_ORA']) for r in terms if r['term']==t), t))[:8]
    fig = plt.figure(figsize=(7.3, 5.9))
    ax = fig.add_axes([.12, .83, .80, .105]); ax.set_gid('data-panel-a')
    image = ax.imshow(values, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    ax.set_yticks(range(4), ['P1 (245)', 'P2 (78)', 'P3 (406)', 'P4 (5)'], fontsize=8)
    ax.set_xticks(range(len(cols)), [d for t, d in cols], rotation=90, fontsize=6.5)
    ax.tick_params(axis='x', length=2, pad=2)
    for i, name in enumerate(types):
        if i: ax.axvline(i*len(donors)-.5, color='white', lw=1.5)
        display = name.replace(' Monocytes', '\nMonocytes')
        ax.text((i+.5)*len(donors)-.5, -.85, display, ha='center', va='bottom', fontsize=7.6)
    cb = fig.colorbar(image, cax=fig.add_axes([.93, .83, .013, .105]), extend='both')
    cb.set_ticks([-2, 0, 2]); cb.set_label(r'$\log_2(\pi/b)$', fontsize=8, labelpad=2)
    panel(fig, 'a', .025, .982)
    ax = fig.add_axes([.40, .26, .39, .46]); ax.set_gid('data-panel-b')
    for row in terms:
        if row['term'] not in ranked: continue
        x = int(row['program']); y = ranked.index(row['term']); q = float(row['q_ORA'])
        matched = float(row['q_expression_matched']); strength = min(-np.log10(max(q, 1e-100)), 15)
        ax.scatter(x, y, s=12+strength*5, c=[strength], cmap='YlGnBu', vmin=0, vmax=15,
                   edgecolors='#87959A', linewidths=.3)
        if q <= .05 and matched <= .05: ax.scatter(x, y, s=12, marker='+', color='#AD3145', linewidths=1)
    ax.set_yticks(range(8), [functional_label(t) for t in ranked], fontsize=8)
    ax.set_xticks(range(4), ['P1', 'P2', 'P3', 'P4']); ax.set_xlim(-.6, 3.6); ax.set_ylim(7.6, -.6)
    ax.tick_params(axis='y', length=2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 15), cmap='YlGnBu'),
                      cax=fig.add_axes([.835, .365, .013, .27]))
    cb.set_ticks([0, 5, 10, 15]); cb.set_label(r'$-\log_{10}q_{\mathrm{ORA}}$ (cap: 15)', fontsize=8, labelpad=4)
    panel(fig, 'b', .025, .76)
    fig.text(.40, .205, '+', color='#AD3145', fontsize=12, va='center')
    fig.text(.425, .205, r'Expression-matched $q\leq0.05$', fontsize=8, va='center')
    cases = list(dict.fromkeys((r['dataset'], r['case_id']) for r in e['functional_coverage']))
    support = []
    for dataset, case in cases:
        rows = [r for r in e['functional_coverage'] if r['dataset']==dataset and r['case_id']==case]
        support.append([sum(int(r['ORA_q_le_005']) for r in rows)>0,
                        sum(int(r['both_q_le_005']) for r in rows)>0])
    ax = fig.add_axes([.12, .075, .50, .087]); ax.set_gid('data-panel-c')
    ax.imshow(np.asarray(support).T, aspect='auto', cmap=ListedColormap(['#DFE5E7', '#007F86']), vmin=0, vmax=1)
    labels = []
    for dataset, case in cases:
        donor, condition = case.split('|')
        labels.append(donor.replace('human', 'H')+(' C' if condition=='ctrl' else ' S' if condition=='stim' else ''))
    ax.set_xticks(range(len(cases)), labels, rotation=90, fontsize=6.8)
    ax.set_yticks([0, 1], ['ORA', 'Matched'], fontsize=8); ax.tick_params(length=0, pad=3)
    ax.axvline(15.5, color='white', lw=1.5); panel(fig, 'c', .025, .19)
    ax = fig.add_axes([.71, .045, .26, .125]); ax.set_gid('data-panel-d'); ax.axis('off')
    table = ax.table(cellText=[['Ribosome', '8/8', '7/8'], ['Chemokine', '3/8', '2/8']],
                     colLabels=['KEGG', 'Ctrl', 'Stim.'], colWidths=[.56, .22, .22], bbox=[0, 0, 1, 1], cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(8)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#A9B6BE'); cell.set_linewidth(.5); cell.set_facecolor('#EDF1F4' if r==0 else 'white')
    panel(fig, 'd', .67, .19)
    return fig


def mechanism(e, base):
    fig, axs = matrix_axes(height=4.6, left=.19, gap=.16, row_gap=.17)
    aliases = [('shared_count4', 'CSPA', 'D'), ('emixed-rna', 'EMixed-RNA', 'o'),
               ('dwls-author-python', 'DWLS pooled', 's'), ('rna-sieve', 'RNA-Sieve', '^')]
    for method, label, mark in aliases:
        rows = sorted([r for r in e['state_curves'] if r['method']==method], key=lambda r:r['strength'])
        drift = sorted([r for r in e['state_drift'] if r['method']==method], key=lambda r:r['strength'])
        axs[0, 0].plot([r['strength'] for r in rows], [r['RMSE'] for r in rows], marker=mark, color=base.COLORS[label], label=label)
        axs[0, 1].plot([r['strength'] for r in drift], [r['donor_macro_L1_drift'] for r in drift], marker=mark, color=base.COLORS[label])
    for ax in axs[0]:
        ax.set_xlabel('Stimulated-state RNA share'); ax.set_xticks([0, .25, .5, .75, 1], ['0', '.25', '.50', '.75', '1'])
        ax.grid(alpha=.12)
    axs[0, 0].set_ylabel('Composition RMSE'); axs[0, 1].set_ylabel(r'False composition drift ($\ell_1$)')
    axs[0, 0].legend(frameon=False, loc='upper left', fontsize=7.1, handlelength=1.2, labelspacing=.2)
    ax = axs[1, 0]
    for y, dataset in enumerate(['Kang', 'Baron']):
        lo, hi = e['reference_ranges']['EMixed-RNA'][dataset]
        ax.plot([lo, hi], [y, y], lw=1.5, color=base.COLORS[dataset])
        points = e['reference_points']['EMixed-RNA'][dataset]
        ax.scatter([r['delta'] for r in points], y+np.linspace(-.14, .14, len(points)),
                   s=20, color=base.COLORS[dataset], edgecolors='white', linewidths=.4, zorder=4)
    ax.set_yticks([0, 1], ['Kang\n8 deletions', 'Baron\n4 deletions'], fontsize=8)
    ax.set_ylim(-.6, 1.6); ax.set_xlabel(r'$\Delta$ RMSE vs EMixed-RNA')
    ax = axs[1, 1]
    rows = [('BLEND default', 'Fixed queries'), ('BLEND default', 'Reduced cohort'),
            ('BLEND EM-MAP', 'Fixed queries'), ('BLEND EM-MAP', 'Reduced cohort')]
    for y, (method, setting) in enumerate(rows):
        lo, hi = e['reference_ranges'][method][setting]
        color = '#007F86' if setting=='Fixed queries' else '#C55E35'
        ax.plot([lo, hi], [y, y], lw=1.5, color=color)
        points = e['reference_points'][method][setting]
        ax.scatter([r['delta'] for r in points], y+np.linspace(-.15, .15, len(points)),
                   s=19, color=color, edgecolors='white', linewidths=.4, zorder=4)
    ax.set_yticks(range(4), ['mixSQP, fixed', 'mixSQP, cohort', 'EM-MAP, fixed', 'EM-MAP, cohort'], fontsize=7.5)
    ax.set_ylim(3.7, -.7); ax.set_xlabel(r'$\Delta$ RMSE vs BLEND (Kang)')
    for ax in axs[1]:
        ax.set_xlim(-.056, .004); ax.set_xticks([-.05, -.025, 0], ['-.050', '-.025', '0'])
        ax.axvline(0, color='#8A969B', ls=':', lw=.9)
    return fig


def efficiency(e, base):
    chosen = [('shared_count4', 'CSPA'), ('emixed-rna', 'EMixed-RNA'), ('dwls-author-python', 'DWLS pooled'),
              ('rna-sieve', 'RNA-Sieve'), ('blend-default-full-rna', 'BLEND mixSQP'),
              ('blend-emmap-full-rna', 'BLEND EM-MAP'), ('bayesprism-full-rna', 'BayesPrism'),
              ('state600m|frozen', 'State 600M'), ('geneformer-cancer104m|frozen', 'Geneformer 104M')]
    fig, axs = matrix_axes(height=4.6, left=.205, gap=.10, row_gap=.14, bottom=.115)
    fields = ['cold_full_pipeline_seconds_median', 'warm_query_seconds_median',
              'sampled_process_tree_peak_RSS_bytes', 'warm_serial_queries_per_second']
    labels = ['Cold start (s)', 'Resident query (s)', 'Peak CPU RSS (MiB)', 'Resident throughput (queries/s)']
    for i, (ax, field, label) in enumerate(zip(axs.ravel(), fields, labels)):
        for dataset, mark, shift in [('kang', 'o', -.12), ('baron', 's', .12)]:
            values = []
            for key, name in chosen:
                row = next(r for r in e['efficiency'] if r['dataset']==dataset and r['method']==key)
                if not row['complete']: raise ValueError('Selected timing group must be complete')
                values.append(row[field]/(1024**2 if 'RSS' in field else 1))
            ax.scatter(values, np.arange(len(values))+shift, s=25, marker=mark, color=base.COLORS[dataset.title()], zorder=3)
        ax.set_xscale('log'); ax.set_ylim(len(chosen)-.45, -.55)
        ax.set_yticks(range(len(chosen)), [r[1] for r in chosen] if i%2==0 else ['']*len(chosen), fontsize=8)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4)); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(axis='x', alpha=.15); ax.set_xlabel(label)
    handles = [Line2D([], [], marker=m, color=base.COLORS[d], ls='none', label=d, markersize=5)
               for d, m in [('Kang', 'o'), ('Baron', 's')]]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.975, 1.015),
               ncol=2, frameon=False, handletextpad=.35, columnspacing=1.1)
    return fig


def figures(e, tables, base):
    typography()
    return [('figure1-overview', lambda: overview(base)),
            ('figure2-accuracy', lambda: accuracy(e, base)),
            ('figure3-biology', lambda: biology(e, tables, base)),
            ('figure4-state-sensitivity', lambda: mechanism(e, base)),
            ('figure5-efficiency', lambda: efficiency(e, base))]


def audit_layout(fig):
    """Check rendered pathway rows and figure-level key against axis labels."""
    fig.canvas.draw(); renderer = fig.canvas.get_renderer()
    from matplotlib.text import Text
    tagged = {t.get_gid():t for t in fig.findobj(Text) if t.get_gid()}
    if 'schematic-rna-share' in tagged:
        if tagged['schematic-rna-share'].get_window_extent(renderer).overlaps(tagged['schematic-yield'].get_window_extent(renderer)):
            raise ValueError('Schematic RNA-recovery equations overlap')
    for ax in fig.axes:
        if ax.get_gid() == 'data-panel-b' and len(ax.get_yticklabels()) == 8:
            boxes = sorted([t.get_window_extent(renderer) for t in ax.get_yticklabels()], key=lambda b:b.y0)
            if any(a.y1 > b.y0 for a, b in zip(boxes, boxes[1:])):
                raise ValueError('Functional term labels overlap; expand spacing or use defined abbreviations')
        for label in [ax.xaxis.label, ax.yaxis.label]:
            if not label.get_visible() or not label.get_text(): continue
            bounds = label.get_window_extent(renderer)
            for key in fig.texts:
                if key.get_gid() or not key.get_visible(): continue
                if bounds.overlaps(key.get_window_extent(renderer)):
                    raise ValueError('Figure key overlaps axis label')
    return {'pathway_rows_and_figure_keys_nonoverlapping': True}
