import json
import tempfile
import unittest
from pathlib import Path
from emfm.evaluation.efficiency.terminal import resolve_formal


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.spec=dict(directory=str(self.root),status=str(self.root/'status.json'),source='original-source',job_id='123')
        self.done=dict(source_commit='original-source',job_id='123',complete=True,diagnostic_only=False)
        self.status=dict(source_commit='original-source',job_id='123',exit_code=0)
        self.save()

    def save(self):
        (self.root/'completed.json').write_text(json.dumps(self.done))
        (self.root/'status.json').write_text(json.dumps(self.status))

    def test_exact_original_formal_terminal_checksums_are_recorded(self):
        r=resolve_formal(self.spec)
        self.assertEqual(r['job_id'],'123');self.assertEqual(len(r['manifest_sha256']),64)
        self.assertEqual(len(r['status_sha256']),64)

    def test_failed_incomplete_or_diagnostic_is_not_formal_success(self):
        for name,value in [('complete',False),('diagnostic_only',True)]:
            original=self.done[name];self.done[name]=value;self.save()
            with self.assertRaisesRegex(ValueError,'successful'):resolve_formal(self.spec)
            self.done[name]=original
        self.status['exit_code']=1;self.save()
        with self.assertRaisesRegex(ValueError,'successful'):resolve_formal(self.spec)

    def test_changed_job_or_source_in_either_record_is_rejected(self):
        for record in [self.done,self.status]:
            for key in ['job_id','source_commit']:
                original=record[key];record[key]='wrong';self.save()
                with self.assertRaisesRegex(ValueError,'declared'):resolve_formal(self.spec)
                record[key]=original

    def test_pending_or_different_request_schema_cannot_be_resolved(self):
        (self.root/'status.json').unlink()
        with self.assertRaises(FileNotFoundError):resolve_formal(self.spec)
        with self.assertRaisesRegex(ValueError,'predeclared'):resolve_formal({**self.spec,'job_id_auto_discover':True})


if __name__=='__main__':unittest.main()
