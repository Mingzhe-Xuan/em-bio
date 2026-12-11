"""Synthetic software checks; production figures are rendered only in Slurm."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts/manuscript'/f'{name}.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

@unittest.skipUnless(importlib.util.find_spec('matplotlib') is not None,
                     'Install the declared manuscript extra for figure tests')
class ManuscriptPipelineTests(unittest.TestCase):
    def test_standalone_source_archive_keeps_inputs_and_excludes_runtime_records(self):
        import zipfile
        build=module('build')
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
            root=Path(folder);work=root/'work';work.mkdir()
            expected={'manuscript.tex':b'main','supporting-information.tex':b'supp',
                      'compile.py':b'portable source-preserving compiler',
                      'references.bib':b'bib','applications-evidence.json':b'synthetic application summary',
                      'Definitions/mdpi.cls':b'original\r\n',
                      'tables/cost.tex':b'table','figures/nature/f.pdf':b'pdf',
                      'figures/icml/f.svg':b'svg'}
            for name,raw in expected.items():
                p=work/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
            (work/'build-status.json').write_text('private runtime record')
            (work/'manuscript.log').write_text('operational paths')
            (work/'figures/completed.json').write_text('producer record')
            target=root/'source.zip';build.package_source(work,target)
            with zipfile.ZipFile(target) as archive:
                self.assertEqual(set(archive.namelist()),set(expected)|{'BUILD.md'})
                for name,raw in expected.items():self.assertEqual(archive.read(name),raw)

    def setUp(self):
        self.render=module('render');self.build=module('build')
        # Only tiny synthetic validation structures are processed locally.
        self.e={'schema':'cspa-manuscript-v1','datasets':self.render.DATASETS,
          'main':[['CSPA','shared_count4',[.1,.2,.3,.4]]],
          'efficiency':[],'state_curves':[]}
        for k in range(22):
            for d in ['kang','baron']:
                self.e['efficiency'].append({'method':str(k),'dataset':d,'complete':not(k==21 and d=='kang'),
                  'cold_full_pipeline_seconds_median':2.,'warm_query_seconds_median':.5,
                  'warm_serial_queries_per_second':2.,'sampled_process_tree_peak_RSS_bytes':1024})
        for s in [0,.25,.5,.75,1]:self.e['state_curves'].append({'method':'synthetic','strength':s,'qualified_queries':40})

    def test_validation_rejects_duplicates_missing_measurements_and_partial_curves(self):
        self.render.validate(self.e)
        bad=json.loads(json.dumps(self.e));bad['main'].append(bad['main'][0])
        with self.assertRaises(ValueError):self.render.validate(bad)
        bad=json.loads(json.dumps(self.e));bad['efficiency'][0]['warm_query_seconds_median']=None
        with self.assertRaises((ValueError,TypeError)):self.render.validate(bad)
        bad=json.loads(json.dumps(self.e));bad['state_curves'].pop()
        with self.assertRaises(ValueError):self.render.validate(bad)

    def test_pinned_biology_requires_manifest_and_full_file_digest(self):
        import hashlib
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as d:
            p=Path(d);(p/'completed.json').write_bytes(b'{}');(p/'tiny.tsv').write_bytes(b'a\tb\n1\t2\n')
            pin={'directory':'.','manifest_sha256':hashlib.sha256(b'{}').hexdigest(),
              'files':{'tiny.tsv':{'size':8,'sha256':hashlib.sha256(b'a\tb\n1\t2\n').hexdigest()}}}
            out=self.render.load_biology({'raw_biology':pin},p);self.assertEqual(out['tiny.tsv'][0]['b'],'2')
            (p/'tiny.tsv').write_bytes(b'a\tb\n1\t3\n')
            with self.assertRaisesRegex(ValueError,'SHA'):self.render.load_biology({'raw_biology':pin},p)

    def test_equal_error_has_neutral_heatmap_color(self):
        norm=self.render.error_ratio_norm()
        self.assertEqual(float(norm(0.)),.5)
        self.assertLess(float(norm(-.1)),.5)
        self.assertGreater(float(norm(1.)),.5)

    def test_method_display_name_persists_without_changing_numeric_artists(self):
        import matplotlib.pyplot as plt
        from matplotlib.text import Text
        import numpy as np
        fig, ax = plt.subplots()
        line, = ax.plot([0, 1], [.3, .7], label='CSPA', color='#007F86')
        ax.set_yticks([.3, .7], ['CSPA', 'Other'])
        ax.set_xlabel('RMSE / CSPA')
        ax.legend()
        cb = fig.colorbar(ax.imshow([[1., 2.], [3., 4.]]), ax=ax)
        cb.set_label('Relative to CSPA')
        before = line.get_xydata().copy()
        bounds = ax.get_position().bounds
        self.render.method_display_name(fig, 'GPGA')
        for _ in range(2):fig.canvas.draw()
        texts = [item.get_text() for item in fig.findobj(match=Text)]
        self.assertFalse(any('CSPA' in text for text in texts))
        self.assertIn('GPGA', texts)
        self.assertIn('RMSE / GPGA', texts)
        self.assertIn('Relative to GPGA', texts)
        np.testing.assert_array_equal(line.get_xydata(), before)
        self.assertEqual(line.get_color(), '#007F86')
        self.assertEqual(ax.get_position().bounds, bounds)
        plt.close(fig)

    def test_timing_table_retains_censoring_and_units(self):
        e={'efficiency':[]}
        for i,key in enumerate(self.build.LABELS):
            e['efficiency'].append({'method':key,'dataset':'kang','complete':i!=3,
              'cold_full_pipeline_seconds_median':1.,'warm_query_seconds_median':.1,
              'sampled_process_tree_peak_RSS_bytes':1048576,'peak_cuda_allocated_bytes':None,
              'warm_serial_queries_per_second':10.,'cold_same_query_RMSE_median':.02})
        out=self.build.timing_table(e,'kang');self.assertIn('NA & NA',out);self.assertIn('1.0 & --',out)
        self.assertEqual(out.count(' & A\\\\')+out.count(' & B\\\\'),22)
        renamed=self.build.timing_table(e,'kang','GPGA')
        self.assertEqual(renamed,out.replace('CSPA','GPGA'))

    def test_build_rejects_changed_figure_or_evidence_bytes(self):
        import hashlib
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
            d=Path(folder);files={}
            names=[s+'/'+n+'.'+x for s in ['nature','icml'] for n in ['figure1-overview','figure2-accuracy','figure3-biology','figure4-state-sensitivity','figure5-efficiency'] for x in ['pdf','svg']]
            names+=['nature-figure-gallery.pdf','icml-figure-gallery.pdf']
            for name in names:
                p=d/name;p.parent.mkdir(exist_ok=True);p.write_bytes(b'synthetic-vector-fixture')
                files[name]={'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            m={'artifacts':files,'styles':['nature','icml'],'scientific_models_refitted':False,'source_commit':'a'*40,'job_id':'123','evidence_sha256':hashlib.sha256(b'evidence').hexdigest()}
            (d/'completed.json').write_text(json.dumps(m))
            self.build.verify_figures(d,b'evidence')
            with self.assertRaisesRegex(ValueError,'matching'):self.build.verify_figures(d,b'changed')
            (d/names[0]).write_bytes(b'tampered-vector-fixture')
            with self.assertRaisesRegex(ValueError,'SHA'):self.build.verify_figures(d,b'evidence')

if __name__=='__main__':unittest.main()
