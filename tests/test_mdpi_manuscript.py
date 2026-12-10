"""Small synthetic checks of the portable three-target manuscript compiler."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('mdpi_compile', ROOT / 'docs/paper/english/compile.py')
BUILD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD)


class EditableMdpiTests(unittest.TestCase):
    def source(self, folder):
        source = Path(folder) / 'editable journal paper'
        source.mkdir()
        for name in ['manuscript.tex', 'supporting-information.tex', 'references.bib',
                     'figures/nature/user.pdf', 'figures/icml/user.svg', 'Definitions/mdpi.cls',
                     'Definitions/logo-mdpi.eps', 'Definitions/logo-updates.eps']:
            p = source / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('user input: ' + name)
        return source

    def fake_run(self, fail_at=0, diagnostic=''):
        self.calls = []
        def run(argv, **kwargs):
            self.calls.append((argv, kwargs['cwd']))
            if len(self.calls) == fail_at:
                return subprocess.CompletedProcess(argv, 1)
            if argv[0] == 'epstopdf':
                Path(argv[1].split('=', 1)[1]).write_bytes(b'synthetic converted publisher EPS')
            elif argv[0] == 'pdflatex':
                out = Path(next(x.split('=', 1)[1] for x in argv if x.startswith('-output-directory=')))
                job = next(x.split('=', 1)[1] for x in argv if x.startswith('-jobname='))
                (out / (job + '.log')).write_text('Output written on ' + job + '.pdf (2 pages, 1000 bytes).\n' + diagnostic)
                (out / (job + '.pdf')).write_bytes(b'synthetic PDF fixture')
            else:
                (kwargs['cwd'] / (argv[1] + '.bbl')).write_text(r'\bibitem[Example(2026)]{one}')
            return subprocess.CompletedProcess(argv, 0)
        return run

    def test_three_targets_use_editable_inputs_and_correct_bibliography_directory(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            source = self.source(folder)
            before = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob('*') if p.is_file()}
            receipt = BUILD.compile_papers(source, run=self.fake_run())
            self.assertEqual(len(self.calls), 17)
            for i, logo in enumerate(['logo-mdpi', 'logo-updates']):
                self.assertEqual(self.calls[i][0][0], 'epstopdf')
                self.assertTrue((source / 'build/Definitions' / (logo + '-eps-converted-to.pdf')).is_file())
            self.assertEqual(set(receipt['targets']), {x[0] for x in BUILD.TARGETS})
            self.assertEqual(set(receipt['inputs']), set(before))
            for i, (job, name, style) in enumerate(BUILD.TARGETS):
                latex, cwd = self.calls[2 + i * 5]
                self.assertEqual(cwd, source)
                self.assertIn('-no-shell-escape', latex)
                self.assertEqual(latex[-1], r'\def\figurestyle{' + style + r'}\input{' + name + '}')
                self.assertEqual(self.calls[2 + i * 5 + 1], (['bibtex', job], source / 'build'))
                self.assertEqual(receipt['targets'][job]['reference_keys'], ['one'])
            for name, raw in before.items():
                self.assertEqual((source / name).read_bytes(), raw)

    def test_tex_failure_stops_all_later_targets(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            source = self.source(folder)
            with self.assertRaises(RuntimeError):
                BUILD.compile_papers(source, run=self.fake_run(fail_at=3))
            self.assertEqual(len(self.calls), 3)
            self.assertFalse((source / 'build/compile-receipt.json').exists())

    def test_unresolved_reference_prevents_a_success_receipt(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            source = self.source(folder)
            with self.assertRaises(RuntimeError):
                BUILD.compile_papers(source, run=self.fake_run(diagnostic='There were undefined references'))
            self.assertEqual(len(self.calls), 7)
            self.assertFalse((source / 'build/compile-receipt.json').exists())

    def test_eps_conversion_failure_stops_before_any_tex_process(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            source = self.source(folder)
            with self.assertRaises(RuntimeError):
                BUILD.compile_papers(source, run=self.fake_run(fail_at=1))
            self.assertEqual(len(self.calls), 1)
            self.assertFalse((source / 'build/compile-receipt.json').exists())


if __name__ == '__main__':
    unittest.main()
