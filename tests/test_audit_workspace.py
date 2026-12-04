import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import shutil
from emfm.infrastructure.audit_workspace import shared_audit_output,shared_task_output


class AuditWorkspaceTests(unittest.TestCase):
    def test_private_identity_and_existing_outputs_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);uid=root.stat().st_uid
            output=shared_audit_output(root/'repository','run1',shm_root=root,owner_id=uid)
            self.assertEqual(output.name,'run1');output.mkdir()
            with self.assertRaises(FileExistsError):shared_audit_output(root/'repository','run1',shm_root=root,owner_id=uid)
            next_path=shared_audit_output(root/'repository','run2',shm_root=root,owner_id=uid)
            self.assertFalse(next_path.exists())
            with self.assertRaisesRegex(ValueError,'identity mismatch'):shared_audit_output(root/'different-repo','run2',shm_root=root,owner_id=uid)
            marker=next_path.parent/'workspace.json';identity=json.loads(marker.read_text());identity['owner_id']=uid+1;marker.write_text(json.dumps(identity))
            with self.assertRaises(ValueError):shared_audit_output(root/'repository','run2',shm_root=root,owner_id=uid)

    def test_unknown_directory_and_unsafe_run_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);uid=root.stat().st_uid;(root/f'em-bio-{uid}-clinical').mkdir()
            with self.assertRaisesRegex(ValueError,'identity'):shared_audit_output(root,'x',shm_root=root,owner_id=uid)
            for value in ('..','../other','a/b'):
                with self.assertRaises(ValueError):shared_audit_output(root,value,shm_root=root,owner_id=uid)

    def test_task_category_identity_space_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);uid=root.stat().st_uid
            out=shared_task_output(root,'one','platform-shift',shm_root=root,owner_id=uid);out.mkdir()
            with self.assertRaises(FileExistsError):shared_task_output(root,'one','platform-shift',shm_root=root,owner_id=uid)
            with self.assertRaises(ValueError):shared_task_output(root/'other','two','platform-shift',shm_root=root,owner_id=uid)
            for category in ('../outside','a/b','..',''):
                with self.assertRaises(ValueError):shared_task_output(root,'two',category,shm_root=root,owner_id=uid)
            with self.assertRaises(ValueError):shared_task_output(root,'../two','platform-shift',shm_root=root,owner_id=uid)
            with patch('shutil.disk_usage',return_value=shutil._ntuple_diskusage(1,1,0)):
                with self.assertRaises(ValueError):shared_task_output(root,'two','platform-shift',shm_root=root,owner_id=uid)
            other=shared_task_output(root,'two','evidence',shm_root=root,owner_id=uid)
            self.assertNotEqual(other.parent,out.parent);self.assertFalse(other.exists())
