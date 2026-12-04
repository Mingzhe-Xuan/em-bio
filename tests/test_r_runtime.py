from pathlib import Path
import tempfile
import unittest
from emfm.infrastructure.r_runtime import runtime_target, relocate_r


class RRuntimeTests(unittest.TestCase):
    def test_existing_target_refused_and_debian_paths_relocated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); target = runtime_target(root); target.mkdir()
            with self.assertRaises(FileExistsError): runtime_target(root)
            prefix = target/'runtime'; rhome = prefix/'usr/lib/R'
            (rhome/'etc').mkdir(parents=True); (rhome/'etc/Renviron.ucf').write_text('R_PLATFORM=x86_64-pc-linux-gnu\n')
            (prefix/'etc/R').mkdir(parents=True); (target/'bin').mkdir()
            text = 'R_HOME_DIR=/usr/lib/R\nR_SHARE_DIR=/usr/share/R/share\nR_INCLUDE_DIR=/usr/share/R/include\nR_DOC_DIR=/usr/share/R/doc\n'
            for relative in ('usr/bin/R', 'usr/lib/R/bin/R'):
                path=prefix/relative; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(text)
            result=relocate_r(target)
            self.assertEqual((prefix/'etc/R/Renviron').read_text(),'R_PLATFORM=x86_64-pc-linux-gnu\n')
            self.assertIn(str(rhome),(prefix/'usr/bin/R').read_text())
            self.assertIn('RHOME=',(target/'bin/Rscript').read_text())
            self.assertIn('blas',result['library_path']); self.assertIn('lapack',result['library_path'])
            with self.assertRaises(FileExistsError): relocate_r(target)

    def test_unexpected_debian_launcher_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'venv'; prefix=target/'runtime'; rhome=prefix/'usr/lib/R'
            (rhome/'etc').mkdir(parents=True);(rhome/'etc/Renviron.ucf').write_text('tiny')
            (prefix/'etc/R').mkdir(parents=True);(prefix/'usr/bin').mkdir(parents=True)
            (prefix/'usr/bin/R').write_text('unexpected launcher')
            with self.assertRaisesRegex(ValueError,'Unexpected Debian'):relocate_r(target)
            self.assertFalse((target/'bin/Rscript').exists())
