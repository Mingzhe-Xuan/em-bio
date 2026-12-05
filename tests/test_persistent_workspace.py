import json
import os
from pathlib import Path
import stat
import tempfile
import types
import unittest
from unittest.mock import patch

from emfm.infrastructure import persistent_workspace as workspace


class PersistentWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base/'owned'
        self.root.mkdir(mode=0o700)
        self.uid = self.root.stat().st_uid
        self.repo = self.base/'repository'
        self.identity = {'repository':str(self.repo.resolve()),'remote':workspace.REMOTE,
                         'uid':self.uid,'purpose':'em-bio-persistent-scientific-artifacts-v1'}
        self.marker = self.root/'workspace.json'
        self.marker.write_text(json.dumps(self.identity))
        self.addCleanup(patch.stopall)
        patch.object(workspace,'_uid',return_value=self.uid).start()
        if os.name=='nt':
            original=Path.lstat
            def linux_permissions(path):
                value=original(path)
                if path.is_relative_to(self.root) and stat.S_ISDIR(value.st_mode):
                    return os.stat_result((stat.S_IFDIR|0o700,*value[1:]))
                return value
            patch.object(Path,'lstat',linux_permissions).start()

    def reserve(self,**kwargs):
        values={'estimated_output_bytes':1024,'scratch_bytes':64*1024**2,**kwargs}
        with patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)) as usage:
            output,record=workspace.persistent_task_output(self.repo,self.root,'clinical','one',**values)
            usage.assert_called_once_with(self.root)
        return output,record

    def test_exact_owned_root_actual_filesystem_budget_and_exclusive_output(self):
        output,record=self.reserve()
        self.assertEqual(output,self.root/'runs/clinical/one')
        self.assertEqual(record['required_free_bytes'],8*1024**3+2048+64*1024**2)
        self.assertTrue(output.is_dir());self.assertFalse(record['ephemeral_output'])
        with self.assertRaises(FileExistsError):self.reserve()

    def test_unknown_or_changed_identity_refuses_without_creating_runs(self):
        for key in self.identity:
            changed={**self.identity,key:'different'};self.marker.write_text(json.dumps(changed))
            with self.subTest(key=key),self.assertRaises(ValueError):self.reserve()
            self.assertFalse((self.root/'runs').exists())

    def test_foreign_or_public_root_and_marker_link_are_rejected(self):
        fake=types.SimpleNamespace(lstat=lambda:types.SimpleNamespace(st_mode=stat.S_IFDIR|0o755,st_uid=self.uid))
        with self.assertRaises(ValueError):workspace._private_directory(fake,self.uid)
        fake.lstat=lambda:types.SimpleNamespace(st_mode=stat.S_IFDIR|0o700,st_uid=self.uid+1)
        with self.assertRaises(ValueError):workspace._private_directory(fake,self.uid)
        fake.lstat=lambda:types.SimpleNamespace(st_mode=stat.S_IFLNK|0o700,st_uid=self.uid)
        with self.assertRaises(ValueError):workspace._private_directory(fake,self.uid)
        original=Path.is_symlink
        with patch.object(Path,'is_symlink',lambda p:p==self.root.parent or original(p)):
            with self.assertRaises(ValueError):self.reserve()
        original_stat=Path.lstat
        def linked_marker(path):
            value=original_stat(path)
            return os.stat_result((stat.S_IFLNK|0o600,*value[1:])) if path==self.marker else value
        with patch.object(Path,'lstat',linked_marker):
            with self.assertRaises(ValueError):self.reserve()
        with patch('os.access',return_value=False):
            with self.assertRaises(ValueError):self.reserve()

    def test_unsafe_names_budgets_and_actual_space_refuse(self):
        for name in ('','..','../other','a/b','a\\b'):
            with self.subTest(name=name),self.assertRaises(ValueError):
                workspace.persistent_task_output(self.repo,self.root,'clinical',name,estimated_output_bytes=1)
        for fields in ({'estimated_output_bytes':-1},{'estimated_output_bytes':True},{'scratch_bytes':1}):
            with self.subTest(fields=fields),self.assertRaises(ValueError):self.reserve(**fields)
        with patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=8*1024**3)):
            with self.assertRaises(ValueError):
                workspace.persistent_task_output(self.repo,self.root,'clinical','one',estimated_output_bytes=1)
        self.assertFalse((self.root/'runs').exists())

    def test_foreign_or_linked_intermediate_directory_refuses(self):
        (self.root/'runs').write_text('unowned type')
        with self.assertRaises(ValueError):self.reserve()


if __name__=='__main__':unittest.main()
