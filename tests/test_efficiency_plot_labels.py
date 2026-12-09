import unittest
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from emfm.evaluation.efficiency.plot_labels import annotate_points


class PlotLabelsTests(unittest.TestCase):
    def test_dense_identifiers_are_legible_and_data_unchanged(self):
        figure,ax=plt.subplots(figsize=(5,4));self.addCleanup(plt.close,figure)
        points=[(str(i+1),1+i*.00001,.1) for i in range(14)]
        dots=ax.scatter([p[1] for p in points],[p[2] for p in points]);before=dots.get_offsets().copy()
        ax.set_xscale('log');ax.set_xlim(.3,3);ax.set_ylim(0,.2);figure.tight_layout()
        labels=annotate_points(ax,points);figure.canvas.draw();renderer=figure.canvas.get_renderer()
        boxes=[Text.get_window_extent(t,renderer).expanded(1.15,1.2) for t in labels]
        self.assertEqual([t.get_text() for t in labels],[p[0] for p in points])
        self.assertTrue((dots.get_offsets()==before).all())
        self.assertTrue(all(not a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:]))
        self.assertTrue(all(ax.bbox.contains(b.x0,b.y0) and ax.bbox.contains(b.x1,b.y1) for b in boxes))
        self.assertEqual([t.xy for t in labels],[(p[1],p[2]) for p in points])

    def test_fixed_order_placement_is_deterministic(self):
        outputs=[]
        for _ in range(2):
            figure,ax=plt.subplots(figsize=(5,4));self.addCleanup(plt.close,figure)
            points=[(str(i),1,.1) for i in range(8)]
            ax.set_xlim(0,2);ax.set_ylim(0,.2);figure.tight_layout()
            outputs.append([a.get_position() for a in annotate_points(ax,points)])
        self.assertEqual(outputs[0],outputs[1])

    def test_complete_result_plotter_keeps_both_tasks_and_censored_group(self):
        from emfm.evaluation.efficiency.reporting import plot_results
        rows=[]
        for dataset in ['kang','baron']:
            for i in range(20):
                cold=1.3**i;warm=1.2**i
                rows.append(dict(method='method_'+str(i),dataset=dataset,complete=i!=3,
                    cold_full_pipeline_seconds_median=cold,cold_full_pipeline_seconds_range=[cold*.95,cold*1.05],
                    warm_query_seconds_median=warm,warm_query_seconds_range=[warm*.9,warm*1.1],
                    sampled_process_tree_peak_RSS_bytes=2**20*(i+1),cold_same_query_RMSE_median=.1+.00001*i))
        with tempfile.TemporaryDirectory() as folder:
            names=plot_results(folder,rows)
            self.assertEqual(len(names),8)
            self.assertTrue(all((Path(folder)/name).stat().st_size>0 for name in names))
            self.assertIn('censored',(Path(folder)/'same-query-accuracy-cost-kang.svg').read_text())


if __name__=='__main__':unittest.main()
