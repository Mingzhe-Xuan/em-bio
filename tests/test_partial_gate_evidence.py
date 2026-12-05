import hashlib
import json
from pathlib import Path
import unittest
import zipfile

import test_pseudomixture_task as fixtures
import test_partial_gate_screen as screen_fixtures
from emfm.data.download import sha256_file
from emfm.infrastructure.partial_gate_evidence import bundle_partial_gate_evidence


class PartialEvidenceTests(unittest.TestCase):
    def test_complete_source_package_and_corruption_scope_provenance_refusal(self):
        with fixtures.original_task_directory():
            Path('configs/emixed-source-v1.json').write_bytes((screen_fixtures.ROOT/'configs/emixed-source-v1.json').read_bytes())
            helper=screen_fixtures.PartialScreenTests();tasks,parent,path,metadata,plan=helper.inputs()
            helper.invoke(helper.entry(),'proof',(tasks,parent,path,metadata))
            root=Path('runs/partial-gate-screen/proof');done=json.loads((root/'completed.json').read_text())
            Path('logs/job-tiny-status.json').write_text(json.dumps({'exit_code':0,'job_id':'tiny','source_commit':'b'*40}))
            record={'output':str(root),'job_id':'tiny','source_commit':'b'*40}
            receipt=Path('submission.json');receipt.write_text(json.dumps(record))
            result=bundle_partial_gate_evidence(receipt,Path('full.zip'))
            self.assertEqual(sha256_file('full.zip'),result['sha256']);self.assertEqual(result['compression'],'deflate')
            with zipfile.ZipFile('full.zip') as archive:
                index=json.loads(archive.read('source-manifest.json'));self.assertEqual(len(index),result['records'])
                self.assertIn('original-author/M1/predictions.npz',archive.namelist())
                self.assertIn('screen/summary.json',archive.namelist())
                for item in index:
                    data=archive.read(item['archive']);self.assertEqual(len(data),item['size'])
                    self.assertEqual(hashlib.sha256(data).hexdigest(),item['sha256'])
            with self.assertRaises(FileExistsError):bundle_partial_gate_evidence(receipt,Path('full.zip'))
            for field,value in (('metrics',143),('eligible_folds',5)):
                changed=dict(done);changed[field]=value;(root/'completed.json').write_text(json.dumps(changed))
                with self.assertRaises(ValueError):bundle_partial_gate_evidence(receipt,Path('bad.zip'))
                (root/'completed.json').write_text(json.dumps(done))
            receipt.write_text(json.dumps({**record,'source_commit':'c'*40}))
            with self.assertRaises(ValueError):bundle_partial_gate_evidence(receipt,Path('bad.zip'))
            receipt.write_text(json.dumps(record))
            original=Path(plan['author_cache']['directory'])/'M1/predictions.npz'
            original.write_bytes(original.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,'artifact'):bundle_partial_gate_evidence(receipt,Path('bad.zip'))
            self.assertFalse(Path('bad.zip').exists())


if __name__=='__main__':unittest.main()
