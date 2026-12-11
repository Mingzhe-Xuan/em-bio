import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import os
import subprocess
import sys

from emfm.evaluation.downstream_applications.presentation import primary_gpga, stage_application_assets


class ApplicationPresentationTests(unittest.TestCase):
    def test_application_figure_entry_requires_slurm_before_inputs(self):
        script=Path(__file__).resolve().parents[1]/'scripts/downstream_applications/figures.py'
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        r=subprocess.run([sys.executable,str(script),'--storage-root','missing','--run-id','test',
                          '--presentation','applications'],capture_output=True,text=True,encoding='utf-8',env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)
        review=script.parents[1]/'manuscript/review_applications.py'
        r=subprocess.run([sys.executable,str(review),'--mdpi','missing','--iclr','missing',
                          '--figures','missing','--output','missing'],capture_output=True,text=True,encoding='utf-8',env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)

    def test_primary_selection_is_not_outcome_or_comparator_selection(self):
        row = dict(method='GPGA', primary=True, eligible=True, panel=1000,
                   endpoint='beta_RNA_vs_HbA1c', spearman={'r': -.4})
        others = [dict(row, method='BLEND', spearman={'r': -.9}),
                  dict(row, primary=False, panel=500, spearman={'r': -.8})]
        self.assertEqual(primary_gpga([row, *others]), row)
        with self.assertRaises(ValueError):primary_gpga([dict(row, eligible=False), *others])
        with self.assertRaises(ValueError):primary_gpga([row, row])

    def test_separate_producer_hashes_and_style_are_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);bundle = root / 'bundle';bundle.mkdir()
            evidence = b'synthetic-publication-summary'
            names = {s+'/'+name+'.'+ext for s in ['nature','icml']
                     for name in ['figure6-applications','application-supp-islet','application-supp-blood']
                     for ext in ['pdf','svg']}
            names |= {'nature-application-gallery.pdf','icml-application-gallery.pdf'}
            artifacts = {}
            for name in names:
                p=bundle/name;p.parent.mkdir(exist_ok=True);p.write_bytes(name.encode())
                artifacts[name]={'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            record=dict(complete=True,presentation='biological-applications',scientific_models_refitted=False,
                        styles=['nature','icml'],source_commit='a'*40,job_id='123',artifacts=artifacts,
                        evidence_summary_sha256=hashlib.sha256(evidence).hexdigest())
            (bundle/'completed.json').write_text(json.dumps(record))
            dest=root/'paper';proof=stage_application_assets(bundle,dest,evidence,style='icml')
            self.assertEqual(len(list(dest.iterdir())),6);self.assertEqual(proof['job_id'],'123')
            with self.assertRaises(ValueError):stage_application_assets(bundle,root/'wrong',b'changed')
            (bundle/'icml/figure6-applications.pdf').write_bytes(b'changed')
            with self.assertRaises(ValueError):stage_application_assets(bundle,root/'changed',evidence)
            self.assertFalse((root/'changed').exists())


if __name__ == '__main__':unittest.main()
