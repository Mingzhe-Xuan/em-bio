"""Compile both editable MDPI article styles and supporting information."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent
TARGETS = [('manuscript-nature', 'manuscript.tex', 'nature'),
           ('manuscript-icml-figures', 'manuscript.tex', 'icml'),
           ('supporting-information', 'supporting-information.tex', 'nature')]


def compile_papers(source=ROOT, output=None, tex_bin=None, run=subprocess.run):
    source = Path(source).resolve()
    output = Path(output or source / 'build').resolve()
    for name in ['manuscript.tex', 'supporting-information.tex', 'references.bib']:
        if not (source / name).is_file():
            raise FileNotFoundError(name + ' is missing from the source directory')
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if tex_bin:
        env['PATH'] = str(Path(tex_bin).resolve()) + os.pathsep + env.get('PATH', '')
    for variable in ['BIBINPUTS', 'BSTINPUTS', 'TEXINPUTS']:
        env[variable] = str(source) + os.pathsep + env.get(variable, '')
    env['TEXINPUTS'] = str(output) + os.pathsep + env['TEXINPUTS']
    env.setdefault('SOURCE_DATE_EPOCH', '1796862340')
    env['max_print_line'] = '160'
    commands, targets = [], {}

    def execute(argv, cwd, logfile):
        with (output / logfile).open('w', encoding='utf-8') as log:
            result = run(argv, cwd=cwd, env=env, stdout=log,
                         stderr=subprocess.STDOUT, text=True, check=False)
        commands.append({'argv': argv, 'returncode': result.returncode})
        if result.returncode:
            raise RuntimeError('Compilation failed; inspect ' + str(output / logfile))

    for eps in sorted((source / 'Definitions').glob('*.eps')):
        converted = output / 'Definitions' / (eps.stem + '-eps-converted-to.pdf')
        converted.parent.mkdir(parents=True, exist_ok=True)
        execute(['epstopdf', '--outfile=' + str(converted), str(eps)], output, eps.stem + '-conversion.log')
        if not converted.is_file():
            raise RuntimeError('Publisher EPS conversion produced no PDF: ' + eps.name)

    for job, name, style in TARGETS:
        tex = r'\def\figurestyle{' + style + r'}\input{' + name + '}'
        latex = ['pdflatex', '-no-shell-escape', '-interaction=nonstopmode',
                 '-halt-on-error', '-file-line-error', '-output-directory=' + str(output),
                 '-jobname=' + job, tex]
        execute(latex, source, job + '-pass1.log')
        execute(['bibtex', job], output, job + '-bibtex-output.log')
        for number in [2, 3, 4]:
            execute(latex, source, job + '-pass' + str(number) + '.log')
        log = (output / (job + '.log')).read_text(encoding='utf-8', errors='replace')
        forbidden = ['There were undefined references', 'There were undefined citations',
                     'Citation `', 'Reference `', 'Missing character:',
                     'Rerun to get cross-references right']
        if any(term in log for term in forbidden):
            raise RuntimeError('Unresolved final TeX diagnostics: ' + job)
        pages = re.findall(r'Output written on .*?\((\d+) pages?[,)]', log, re.S)
        if not pages or int(pages[-1]) < 1:
            raise RuntimeError('Missing PDF page count: ' + job)
        bibliography = (output / (job + '.bbl')).read_text(encoding='utf-8')
        cited = re.findall(r'\\bibitem(?:\[[\s\S]*?\])?\{([^}]+)\}', bibliography)
        pdf = output / (job + '.pdf')
        if not pdf.is_file() or not cited:
            raise RuntimeError('A compiled PDF and bibliography are required: ' + job)
        targets[job] = {'pages': int(pages[-1]), 'reference_count': len(cited),
                        'reference_keys': sorted(cited),
                        'pdf_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest()}
    inputs = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in source.rglob('*') if p.is_file() and output not in p.parents
              and p.suffix in ['.tex', '.bib', '.cls', '.sty', '.bst', '.pdf', '.svg', '.eps', '.png']}
    result = {'targets': targets, 'inputs': inputs, 'commands': commands}
    (output / 'compile-receipt.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tex-bin', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'build')
    args = parser.parse_args()
    for program in ['pdflatex', 'bibtex', 'epstopdf']:
        candidate = args.tex_bin / program if args.tex_bin else program
        if not shutil.which(str(candidate)):
            parser.error(program + ' not found; set --tex-bin to your TeX Live binary directory')
    result = compile_papers(output=args.output_dir, tex_bin=args.tex_bin)
    for name, record in result['targets'].items():
        print(name + ':', record['pages'], 'pages,', record['reference_count'], 'references')


if __name__ == '__main__':
    main()
