from pathlib import Path
import subprocess
import unittest

from emfm.infrastructure.source_admission import compare_scientific_manifests,prove_standalone_additions

ROOT=Path(__file__).resolve().parents[1]


class SourceAdmissionTests(unittest.TestCase):
    def test_only_explicit_additions_preserve_every_existing_scientific_file(self):
        base={'src/model.py':'a','configs/protocol.json':'b'}
        result=compare_scientific_manifests(base,{**base,'scripts/audit.py':'c'},['scripts/audit.py'])
        self.assertTrue(result['all_existing_scientific_files_identical']);self.assertEqual(result['existing_files'],2)
        for candidate in ({'src/model.py':'changed','configs/protocol.json':'b'}, {'src/model.py':'a'}, {**base,'src/unknown.py':'c'}):
            with self.subTest(candidate=candidate),self.assertRaises(ValueError):compare_scientific_manifests(base,candidate,['scripts/audit.py'])

    def test_actual_git_tree_identity_and_unsafe_ref_refusal(self):
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        result=prove_standalone_additions(ROOT,commit,commit,[])
        self.assertGreater(result['existing_files'],100)
        self.assertEqual(result['added_scientific_files'],[])
        with self.assertRaises(ValueError):prove_standalone_additions(ROOT,'--help',commit,[])


if __name__=='__main__':unittest.main()
