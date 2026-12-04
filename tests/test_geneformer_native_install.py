import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

spec=importlib.util.spec_from_file_location('native_install',Path(__file__).resolve().parents[1]/'scripts/install_geneformer_native.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class NativePackageTests(unittest.TestCase):
    def test_exact_members_integrity_and_duplicate_path_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            archive=Path(directory)/'source.zip';data=b'original source'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('p/geneformer/__init__.py',data)
            manifest={'archive_prefix':'p','archive_size':archive.stat().st_size,
                      'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
                      'assets':[{'path':'geneformer/__init__.py','size':len(data),'sha256':hashlib.sha256(data).hexdigest()}]}
            self.assertEqual(module.verified_members(archive,manifest),{'geneformer/__init__.py':data})
            bad=json.loads(json.dumps(manifest));bad['assets'][0]['sha256']='0'*64
            with self.assertRaises(ValueError):module.verified_members(archive,bad)
            bad=json.loads(json.dumps(manifest));bad['assets'].append(bad['assets'][0])
            with self.assertRaises(ValueError):module.verified_members(archive,bad)
            for name in ('p/../escape','/escape','p/unsafe\\path'):
                with zipfile.ZipFile(archive,'w') as z:z.writestr(name,data)
                bad={**manifest,'archive_size':archive.stat().st_size,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
                     'assets':[{'path':name[2:] if name.startswith('p/') else name,'size':len(data),'sha256':hashlib.sha256(data).hexdigest()}]}
                with self.assertRaises(ValueError):module.verified_members(archive,bad)

    def test_command_is_offline_and_targets_only_gf(self):
        root=Path.cwd().resolve();command=module.install_command(root,root/'cache/foundation-source/p')
        self.assertEqual(Path(command[0]),root/'.venv-gf/bin/python')
        for flag in ('--no-deps','--no-index','--no-build-isolation'):self.assertIn(flag,command)
        self.assertNotIn('.venv-fm',' '.join(command))
        with self.assertRaises(ValueError):module.install_command(root,root/'arbitrary')
