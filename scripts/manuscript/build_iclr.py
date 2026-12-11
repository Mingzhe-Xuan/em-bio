"""Stage the exact editable ICLR tree and compile it inside Slurm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--figures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tex-bin', type=Path, required=True)
    parser.add_argument('--applications', type=Path)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Production compilation requires Slurm')
    if not args.source.is_absolute():
        args.source = Path(__file__).resolve().parents[2] / args.source
    if args.output.exists():
        raise ValueError('A fresh output directory is required')
    args.output.mkdir(parents=True)
    source = args.output / 'source'
    shutil.copytree(args.source, source, ignore=shutil.ignore_patterns('build', '*.aux', '*.bbl', '*.blg', '*.log', '*.out', '__pycache__'))
    manifest = json.loads((source / 'figure-provenance.json').read_text(encoding='utf-8'))
    producer = json.loads((args.figures / 'completed.json').read_text(encoding='utf-8'))
    method = re.search(r'\\newcommand\{\\method\}\{(CSPA|GPGA)\}', (source / 'main.tex').read_text(encoding='utf-8'))
    if not method or producer.get('method_display_name', 'CSPA') != method.group(1):
        raise ValueError('Figure and manuscript method names differ')
    if producer['source_commit'] != manifest['original_figure_source_commit']:
        raise ValueError('Original figure producer differs')
    for name, record in manifest['files'].items():
        if '/' in name.removeprefix('figures/'):
            raise ValueError('Flat paper figure basenames are required')
        original = args.figures / 'icml' / Path(name).name
        raw = original.read_bytes()
        if len(raw) != record['size'] or hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError('Original figure size/SHA mismatch: ' + name)
        (source / name).write_bytes(raw)
    application_proof=None
    if args.applications:
        from emfm.evaluation.downstream_applications.presentation import stage_application_assets
        application_proof=stage_application_assets(args.applications,source/'figures',(source/'applications-evidence.json').read_bytes(),style='icml')
    status = {'complete': False, 'job_id': os.environ['SLURM_JOB_ID'],
              'application_figures': application_proof,
              'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT']}
    try:
        subprocess.run([os.sys.executable, str(source / 'compile.py'), '--tex-bin', str(args.tex_bin)], check=True)
        receipt = json.loads((source / 'build/compile-receipt.json').read_text(encoding='utf-8'))
        shutil.copyfile(source / 'build/main.pdf', args.output / 'cspa-iclr2027.pdf')
        shutil.copyfile(source / 'build/compile-receipt.json', args.output / 'compile-receipt.json')
        with zipfile.ZipFile(args.output / 'cspa-iclr2027-source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(source.rglob('*')):
                if path.is_file() and 'build' not in path.relative_to(source).parts and '__pycache__' not in path.parts:
                    archive.write(path, path.relative_to(source).as_posix())
        status.update(complete=True, main_pages=receipt['main_pages'], reference_count=receipt['reference_count'])
    except BaseException as error:
        status['error'] = str(error)
        raise
    finally:
        status['artifacts'] = {p.name: {'size': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                               for p in args.output.iterdir() if p.suffix in ['.pdf', '.zip']}
        (args.output / 'build-status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
    print('EDITABLE_ICLR_SOURCE_AND_PDF_COMPLETE')


if __name__ == '__main__':
    main()
