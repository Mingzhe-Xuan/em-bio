import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('iclr_compile', ROOT / 'docs/paper/iclr/compile.py')
BUILD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD)


class EditableIclrTests(unittest.TestCase):
    def fake_run(self, pages=9, fail_at=0, diagnostics=''):
        self.calls = []
        def run(argv, **kwargs):
            self.calls.append((argv, kwargs['cwd']))
            if fail_at and len(self.calls) == fail_at:
                return subprocess.CompletedProcess(argv, 1)
            if argv[0] == 'pdflatex':
                out = Path(next(x.split('=', 1)[1] for x in argv if x.startswith('-output-directory=')))
                (out / 'main.log').write_text('CSPA-MAIN-PAGES:' + str(pages) + '\n' + diagnostics)
                (out / 'main.pdf').write_bytes(b'synthetic PDF fixture')
            else:
                out = kwargs['cwd']
                (out / 'main.bbl').write_text('\\bibitem[Example(2026)]{one}\nSynthetic reference')
            return subprocess.CompletedProcess(argv, 0)
        return run

    def source(self, folder):
        source = Path(folder) / 'editable paper';source.mkdir()
        (source / 'main.tex').write_text('user text')
        (source / 'references.bib').write_text('user bibliography')
        (source / 'figure.pdf').write_bytes(b'user edited figure')
        return source

    def test_direct_build_uses_local_inputs_and_preserves_user_edits(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            source = self.source(folder)
            before = {p.name: p.read_bytes() for p in source.iterdir()}
            receipt = BUILD.compile_paper(source, run=self.fake_run())
            self.assertEqual(len(self.calls), 5)
            self.assertEqual(self.calls[0][1], source)
            self.assertEqual(self.calls[1][1], source / 'build')
            self.assertIn('-no-shell-escape', self.calls[0][0])
            self.assertEqual(receipt['main_pages'], 9)
            self.assertEqual(receipt['reference_keys'], ['one'])
            self.assertEqual(set(receipt['inputs']), set(before))
            for name, raw in before.items():self.assertEqual((source / name).read_bytes(), raw)

    def test_tex_failure_stops_before_bibliography_and_leaves_sources_intact(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            source = self.source(folder)
            with self.assertRaises(RuntimeError):BUILD.compile_paper(source, run=self.fake_run(fail_at=1))
            self.assertEqual(len(self.calls), 1)
            self.assertEqual((source / 'main.tex').read_text(), 'user text')
            self.assertFalse((source / 'build/compile-receipt.json').exists())

    def test_overlength_and_unresolved_references_are_rejected(self):
        for pages, diagnostic in [(10, ''), (0, ''), (9, 'There were undefined references')]:
            with self.subTest(pages=pages), tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
                source = self.source(folder)
                with self.assertRaises(RuntimeError):BUILD.compile_paper(source, run=self.fake_run(pages, diagnostics=diagnostic))
                self.assertFalse((source / 'build/compile-receipt.json').exists())


if __name__ == '__main__':unittest.main()
