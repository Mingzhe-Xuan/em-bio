from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from emfm.data.download import sha256_file
from emfm.infrastructure.evidence import bundle_platform_evidence
from emfm.evaluation.platform_summary import FAMILY_MODELS
from test_platform_summary import tiny_scores


class ScalarSummaryEntryTests(unittest.TestCase):
    def exercise(self,fault=None):
        spec=importlib.util.spec_from_file_location('tiny_scalar_summary',Path(__file__).resolve().parents[1]/'scripts/summarize_platform_shift.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        rows=tiny_scores()
        with tempfile.TemporaryDirectory() as directory:
            previous=Path.cwd()
            try:
                os.chdir(directory);Path('logs').mkdir();Path('out').mkdir();jobs={}
                for number,family in enumerate(FAMILY_MODELS):
                    root=Path('source')/family;root.mkdir(parents=True);job=str(number)
                    with (root/'metrics.jsonl').open('w') as f:
                        for row in rows:
                            if row['family']==family:f.write(json.dumps(row)+'\n')
                    if family=='classical':
                        for i in range(40):
                            path=root/f'count_tiny{i}'/'fit_diagnostics.json';path.parent.mkdir()
                            path.write_text(json.dumps({'count-em':[{'converged':True,'frank_wolfe_gap_per_read':1e-12}]}))
                    config={'commit':'a'*40,'job_id':job,'protocol_sha256':'p'*64,'family':family,
                        'trained_cases':80,'target_folds':160}
                    artifacts={p.relative_to(root).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)}
                        for p in root.rglob('*') if p.is_file()}
                    (root/'config.json').write_text(json.dumps(config))
                    done={**config,'config_sha256':sha256_file(root/'config.json'),'seconds':1.,
                        'unique_count_reference_fits':40 if family=='classical' else 0,'artifacts':artifacts}
                    (root/'completed.json').write_text(json.dumps(done))
                    Path('logs/job-'+job+'-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'a'*40,'job_id':job}))
                    jobs[family]={'output':str(root),'job_id':job}
                receipt=Path('submission.json');receipt.write_text(json.dumps({'source_commit':'a'*40,'protocol_sha256':'p'*64,
                    'trained_cases_per_family':80,'target_folds_per_family':160,'jobs':jobs}))
                metadata=bundle_platform_evidence(receipt,Path('out/evidence.zip'))
                Path('out/metadata.json').write_text(json.dumps(metadata))
                destination=Path('adopted');destination.mkdir()
                with zipfile.ZipFile('out/evidence.zip') as archive:archive.extractall(destination)
                if fault=='member':(destination/'classical/metrics.jsonl').write_text('bad')
                elif fault=='zip':Path('out/evidence.zip').write_bytes(b'corrupt')
                elif fault=='manifest':
                    path=destination/'source-manifest.json';manifest=json.loads(path.read_text());manifest[0]['source']='different';path.write_text(json.dumps(manifest))
                args=['summary','--evidence-directory','adopted','--bundle','out/evidence.zip','--bundle-metadata','out/metadata.json',
                    '--output','out/summary.json']
                with patch('sys.argv',args),redirect_stdout(io.StringIO()):
                    if fault:
                        with self.assertRaises(ValueError):module.main()
                        self.assertFalse(Path('out/summary.json').exists());return
                    module.main()
                summary=json.loads(Path('out/summary.json').read_text())
                self.assertEqual(summary['scalar_rows'],2880);self.assertEqual(len(summary['by_condition']),72)
                self.assertEqual(summary['count_convergence']['raw_fits'],40)
                self.assertEqual(summary['count_convergence']['unconverged_fits'],0)
                self.assertEqual(summary['bundle_sha256'],metadata['sha256'])
            finally:os.chdir(previous)

    def test_full_scalar_grid_source_chain_and_opaque_hashes(self):self.exercise()

    def test_changed_archive_member_or_manifest_refuses_before_summary(self):
        for fault in ('member','zip','manifest'):self.exercise(fault)


if __name__=='__main__':unittest.main()
