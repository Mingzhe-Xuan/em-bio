"""Compile the editable paper without changing any source or figure input."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent


def compile_paper(source=ROOT, output=None, tex_bin=None, run=subprocess.run):
    source = Path(source).resolve()
    output = Path(output or source / 'build').resolve()
    if not (source / 'main.tex').is_file():
        raise FileNotFoundError('main.tex is missing from the source directory')
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if tex_bin:
        env['PATH'] = str(Path(tex_bin).resolve()) + os.pathsep + env.get('PATH', '')
    for variable in ['BIBINPUTS', 'BSTINPUTS', 'TEXINPUTS']:
        env[variable] = str(source) + os.pathsep + env.get(variable, '')
    env.setdefault('SOURCE_DATE_EPOCH', '1796862340')
    env['max_print_line'] = '160'
    commands = []
    def execute(argv, cwd, logfile):
        with (output / logfile).open('w', encoding='utf-8') as log:
            result = run(argv, cwd=cwd, env=env, stdout=log,
                         stderr=subprocess.STDOUT, text=True, check=False)
        commands.append({'argv': argv, 'returncode': result.returncode})
        if result.returncode:
            raise RuntimeError('Compilation failed; inspect ' + str(output / logfile))
    latex = ['pdflatex', '-no-shell-escape', '-interaction=nonstopmode',
             '-halt-on-error', '-file-line-error', '-output-directory=' + str(output),
             '-jobname=main', 'main.tex']
    execute(latex, source, 'pass1.log')
    execute(['bibtex', 'main'], output, 'bibtex-output.log')
    for number in [2, 3, 4]:
        execute(latex, source, 'pass' + str(number) + '.log')
    log = (output / 'main.log').read_text(encoding='utf-8', errors='replace')
    forbidden = ['There were undefined references', 'There were undefined citations',
                 'Citation `', 'Reference `', 'Missing character:',
                 'Rerun to get cross-references right']
    if any(term in log for term in forbidden):
        raise RuntimeError('Unresolved final TeX diagnostics; inspect main.log')
    page_counts = re.findall(r'CSPA-MAIN-PAGES:(\d+)', log)
    if not page_counts:
        raise RuntimeError('Missing main-text page counter in final TeX log')
    pages = int(page_counts[-1])
    if not 1 <= pages <= 9:
        raise RuntimeError(f'Main text has {pages} pages; ICLR submission limit is 9')
    bibliography = (output / 'main.bbl').read_text(encoding='utf-8')
    cited = re.findall(r'\\bibitem(?:\[[\s\S]*?\])?\{([^}]+)\}', bibliography)
    pdf = output / 'main.pdf'
    if not pdf.is_file() or not cited:
        raise RuntimeError('A compiled PDF and bibliography are required')
    inputs = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in source.rglob('*') if p.is_file() and output not in p.parents
              and p.suffix in ['.tex', '.bib', '.sty', '.bst', '.pdf', '.svg']}
    result = {'main_pages': pages, 'reference_count': len(cited),
              'reference_keys': sorted(cited), 'inputs': inputs,
              'pdf_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(),
              'commands': commands}
    (output / 'compile-receipt.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tex-bin', type=Path, help='Directory containing pdflatex and bibtex')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'build')
    args = parser.parse_args()
    for program in ['pdflatex', 'bibtex']:
        candidate = (args.tex_bin / program) if args.tex_bin else program
        if not shutil.which(str(candidate)):
            parser.error(program + ' not found; set --tex-bin to your TeX Live binary directory')
    result = compile_paper(output=args.output_dir, tex_bin=args.tex_bin)
    print('PDF:', (args.output_dir / 'main.pdf').resolve())
    print('Main pages:', result['main_pages'], 'References:', result['reference_count'])


if __name__ == '__main__':
    main()
