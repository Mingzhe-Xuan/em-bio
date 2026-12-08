import ast,os,shutil,subprocess,tempfile,unittest
from pathlib import Path


def installation_code():
    tree=ast.parse(Path('scripts/external_baselines/install_authors.py').read_text(encoding='utf-8'))
    values=[n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='code' for t in n.targets)
        and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str)]
    if len(values)!=1:raise AssertionError('One actual native installer R body required')
    return values[0]


class PinnedRInstallationTests(unittest.TestCase):
    def test_actual_pure_r_install_accepts_native_version_normalization_and_keeps_guards(self):
        rscript=os.environ.get('EMFM_TEST_RSCRIPT') or shutil.which('Rscript')
        if os.name=='nt' and rscript and not os.environ.get('EMFM_TEST_RSCRIPT'):
            for candidate in [Path(rscript).parent/'x64/Rterm.exe',Path(rscript).parent/'Rterm.exe']:
                if candidate.is_file():rscript=str(candidate);break
        self.assertTrue(rscript,'Actual Rscript required; set EMFM_TEST_RSCRIPT, do not skip version guard tests')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'fixture-source';source.mkdir();(source/'R').mkdir()
            lib=root/'external-baselines-v1/r/runtime/library';lib.mkdir(parents=True)
            description='Package: emfmversionfixture\nVersion: 2.0-3\nTitle: Tiny Version Guard Fixture\nDescription: Exercises the actual private package installer without compilation.\nAuthor: Test Maintainer\nMaintainer: Test Maintainer <test@example.invalid>\nLicense: MIT\n'
            (source/'DESCRIPTION').write_text(description)
            (source/'NAMESPACE').write_text('export(hello)\n')
            (source/'R/hello.R').write_text('hello <- function() 42\n')
            env=os.environ.copy();env['R_LIBS_USER']=str(lib);env['R_LIBS_SITE']=''
            code_path=root/'actual-installer.R';code_path.write_text(installation_code(),encoding='utf-8')
            command=([rscript,'--vanilla','--slave','-f',str(code_path),'--args',str(source)]
                if Path(rscript).name.lower()=='rterm.exe' else [rscript,'--vanilla',str(code_path),str(source)])
            def execute():return subprocess.run(command,env=env,capture_output=True,encoding='utf-8',timeout=60)
            first=execute();self.assertEqual(first.returncode,0,first.stdout+first.stderr)
            self.assertIn('PINNED_AUTHOR_READY',first.stdout)
            installed=lib/'emfmversionfixture';marker=installed/'external-author-source.txt';self.assertTrue(marker.is_file())
            repeat=execute();self.assertEqual(repeat.returncode,0,repeat.stdout+repeat.stderr)
            (source/'DESCRIPTION').write_text(description.replace('2.0-3','2.0-4'))
            wrong=execute();self.assertNotEqual(wrong.returncode,0)
            (source/'DESCRIPTION').write_text(description)
            original_marker=marker.read_text();marker.write_text(str(root/'unrelated'))
            unrelated=execute();self.assertNotEqual(unrelated.returncode,0)
            marker.write_text(original_marker);marker.unlink()
            unmarked=execute();self.assertNotEqual(unmarked.returncode,0)
            self.assertFalse(marker.exists())

    def test_slurm_guard_before_installation_and_directory_creation(self):
        import sys
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        p=subprocess.run([sys.executable,'scripts/external_baselines/install_authors.py','--rscript','absent','--source-cache','absent',
            '--storage-root','absent','--run-id','tiny','--expected-source','a'*40],env=env,capture_output=True,encoding='utf-8')
        self.assertNotEqual(p.returncode,0);self.assertIn('requires Slurm',p.stderr)


if __name__=='__main__':unittest.main()
