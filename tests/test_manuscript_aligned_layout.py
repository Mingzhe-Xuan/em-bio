"""Synthetic layout/semantic checks; real paper evidence is rendered in Slurm."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts/manuscript'/f'{name}.py')
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def fixture():
    methods = [('shared_count4', 'CSPA'), ('emixed-rna', 'EMixed-RNA'),
               ('dwls-author-python', 'DWLS pooled'), ('rna-sieve', 'RNA-Sieve')]
    e = {'main': [['CSPA', 'shared_count4', [.10, .12, .14, .16]]],
         'source_prediction': {'kang': [1., 1.001, 1.003, 1.004, 1.005],
                               'baron': [2., 2.003, 2.007, 2.009, 2.012]},
         'random_range': [[.11, .12, .13], [.13, .14, .15], [.15, .16, .17], [.17, .18, .19]],
         'capacity': [[1, [.2, .2, .2, .2]], [2, [.1, .13, .20, .18]],
                      [4, [.10, .12, .21, .16]], [8, [.11, .13, None, .15]], [16, [.10, .14, None, .16]]],
         'state_curves': [], 'state_drift': [], 'reference_ranges': {}, 'reference_points': {},
         'efficiency': [], 'functional_coverage': []}
    for i in range(1, 10): e['main'].append(['Synthetic '+str(i), str(i), [.1+i*.01, .12+i*.01, .14+i*.01, .16+i*.01]])
    for j, (method, _) in enumerate(methods):
        for strength in [0, .25, .5, .75, 1]:
            e['state_curves'].append({'method': method, 'strength': strength, 'RMSE': .02+j*.01+strength*.2})
            e['state_drift'].append({'method': method, 'strength': strength, 'donor_macro_L1_drift': strength*(.7+j*.1)})
    definitions = {'EMixed-RNA': {'Kang': 8, 'Baron': 4},
                   'BLEND default': {'Fixed queries': 8, 'Reduced cohort': 8},
                   'BLEND EM-MAP': {'Fixed queries': 8, 'Reduced cohort': 8}}
    for method, groups in definitions.items():
        e['reference_points'][method] = {}; e['reference_ranges'][method] = {}
        for setting, count in groups.items():
            values = np.linspace(-.05, -.004, count)
            e['reference_points'][method][setting] = [{'delta': float(v)} for v in values]
            e['reference_ranges'][method][setting] = [float(values.min()), float(values.max())]
    timing = ['shared_count4', 'emixed-rna', 'dwls-author-python', 'rna-sieve',
              'blend-default-full-rna', 'blend-emmap-full-rna', 'bayesprism-full-rna',
              'state600m|frozen', 'geneformer-cancer104m|frozen']
    for i, method in enumerate(timing):
        for dataset in ['kang', 'baron']:
            e['efficiency'].append({'method': method, 'dataset': dataset, 'complete': True,
                'cold_full_pipeline_seconds_median': .7*2**i,
                'warm_query_seconds_median': .05*2**i,
                'sampled_process_tree_peak_RSS_bytes': (120+i*150)*1024**2,
                'warm_serial_queries_per_second': 10/2**i})
    for i in range(20):
        dataset = 'kang' if i < 16 else 'baron'
        case = str(101+i//2)+('|'+'ctrl' if i%2==0 else '|'+'stim') if i<16 else 'human'+str(i-15)+'|baseline'
        for program in range(4):
            e['functional_coverage'].append({'dataset': dataset, 'case_id': case,
                'ORA_q_le_005': 1, 'both_q_le_005': int(i%5 != 0)})
    tables = {'source_response.tsv': [], 'enrichment_all.tsv': []}
    for kind in ['B cells', 'CD14+ Monocytes', 'CD4 T cells', 'CD8 T cells', 'FCGR3A+ Monocytes', 'NK cells']:
        for donor in ['101', '102', '103', '104', '105', '106', '107']:
            for program in range(4):
                tables['source_response.tsv'].append({'dataset': 'kang', 'case_id': '101|ctrl',
                    'type': kind, 'source_donor': donor, 'program': str(program),
                    'log2_relative_allocation': str((program-1.5)/2)})
    for i in range(8):
        for program in range(4):
            terms = ['Synthetic multiword biological pathway with a descriptive label '+str(j) for j in range(8)]
            terms[4] = 'L13a-mediated translational silencing of Ceruloplasmin expression'
            terms[6] = 'Nonsense Mediated Decay (NMD) enhanced by the Exon Junction Complex (EJC)'
            terms[7] = 'Nonsense Mediated Decay (NMD) independent of the Exon Junction Complex (EJC)'
            tables['enrichment_all.tsv'].append({'dataset': 'kang', 'case_id': '101|ctrl',
                'term': terms[i],
                'program': str(program), 'q_ORA': str(.001*(i+1)*(program+1)),
                'q_expression_matched': str(.01 if program==0 else .3)})
    return e, tables


class AlignedManuscriptTests(unittest.TestCase):
    def setUp(self):
        self.base = module('render'); self.layout = module('aligned')
        self.base.theme('icml'); self.layout.typography(); self.e, self.tables = fixture()

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_comparable_panel_rectangles_share_row_and_column_bounds(self):
        for maker in [self.layout.accuracy, self.layout.mechanism, self.layout.efficiency]:
            fig = maker(self.e, self.base)
            axes = [a for a in fig.axes if (a.get_gid() or '').startswith('data-panel-')]
            self.assertEqual(len(axes), 4)
            boxes = [a.get_position().bounds for a in axes]
            np.testing.assert_allclose([b[2:] for b in boxes], np.tile(boxes[0][2:], (4, 1)), atol=1e-12)
            self.assertEqual(boxes[0][0], boxes[2][0]); self.assertEqual(boxes[1][0], boxes[3][0])
            self.assertEqual(boxes[0][1], boxes[1][1]); self.assertEqual(boxes[2][1], boxes[3][1])
            self.assertTrue(all(not a.get_title() for a in axes))

    def test_accuracy_values_and_incomplete_capacity_are_preserved(self):
        fig = self.layout.accuracy(self.e, self.base); axes = fig.axes[:4]
        values = np.array([r[2] for r in self.e['main']])
        np.testing.assert_allclose(axes[0].images[0].get_array(), np.log2(values/values[0]))
        self.assertEqual(len(axes[0].texts), 40)
        self.assertTrue(np.isnan(axes[3].lines[2].get_ydata()[3:]).all())
        self.assertEqual(axes[0].images[0].norm(0.), .5)

    def test_all_actual_reference_identity_points_are_retained(self):
        fig = self.layout.mechanism(self.e, self.base); left, right = fig.axes[2:4]
        self.assertEqual(sum(len(c.get_offsets()) for c in left.collections), 12)
        self.assertEqual(sum(len(c.get_offsets()) for c in right.collections), 32)
        for ax, method in [(left, 'EMixed-RNA'), (right, None)]:
            actual = np.sort(np.concatenate([c.get_offsets()[:, 0] for c in ax.collections]))
            expected = np.sort([p['delta'] for m, groups in self.e['reference_points'].items()
                                if (m==method if method else m.startswith('BLEND'))
                                for points in groups.values() for p in points])
            np.testing.assert_allclose(actual, expected)

    def test_biology_keeps_full_source_grid_terms_and_all_twenty_cases(self):
        fig = self.layout.biology(self.e, self.tables, self.base)
        a, b, c = [next(ax for ax in fig.axes if ax.get_gid()=='data-panel-'+letter) for letter in 'abc']
        self.assertEqual(a.images[0].get_array().shape, (4, 42))
        self.assertEqual(len(b.get_yticklabels()), 8)
        support = c.images[0].get_array(); self.assertEqual(support.shape, (2, 20))
        self.assertTrue(np.all(support[0])); self.assertEqual(int(np.sum(support[1])), 16)
        self.assertEqual(len(c.get_xticklabels()), 20)
        self.assertEqual(self.layout.functional_label('Nonsense Mediated Decay (NMD) enhanced by the Exon Junction Complex (EJC)'), 'NMD, EJC-enhanced')
        self.assertEqual(self.layout.functional_label('Nonsense Mediated Decay (NMD) independent of the Exon Junction Complex (EJC)'), 'NMD, EJC-independent')

    def test_text_stays_inside_canvas_and_timing_points_remain_complete(self):
        import matplotlib.text
        for style in ['nature', 'icml']:
            self.base.theme(style)
            figures = [maker() for _, maker in self.layout.figures(self.e, self.tables, self.base)]
            for fig in figures:
                fig.canvas.draw(); renderer = fig.canvas.get_renderer(); boundary = fig.bbox
                self.layout.audit_layout(fig)
                tick_labels = set(); drawn_tick_labels = set()
                for ax in fig.axes:
                    for axis in [ax.xaxis, ax.yaxis]:
                        for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                            tick_labels.update([tick.label1, tick.label2])
                        if ax.axison and axis.get_visible():
                            for tick in axis._update_ticks():
                                drawn_tick_labels.update([tick.label1, tick.label2])
                for text in fig.findobj(matplotlib.text.Text):
                    if not text.get_visible() or not text.get_text(): continue
                    if text in tick_labels and text not in drawn_tick_labels: continue
                    box = text.get_window_extent(renderer)
                    self.assertGreaterEqual(box.x0, boundary.x0-3, text.get_text())
                    self.assertLessEqual(box.x1, boundary.x1+3, text.get_text())
                    self.assertGreaterEqual(box.y0, boundary.y0-3, text.get_text())
                    self.assertLessEqual(box.y1, boundary.y1+3, text.get_text())
                if fig is figures[2]:
                    ax = next(a for a in fig.axes if a.get_gid()=='data-panel-b')
                    labels = sorted([t.get_window_extent(renderer) for t in ax.get_yticklabels()], key=lambda b:b.y0)
                    self.assertTrue(all(a.y1 <= b.y0 for a, b in zip(labels, labels[1:])))
            for ax in figures[-1].axes:
                self.assertEqual(sum(len(c.get_offsets()) for c in ax.collections), 18)


if __name__ == '__main__': unittest.main()
