"""Compile current author text against immutable scientific manuscript assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--parent-manifest-sha256', required=True)
    p.add_argument('--applications-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rename-datasets', action='store_true')
    a = p.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('EMFM_SOURCE_DIRECTORY')
    assert digest(a.parent/'completed.json') == a.parent_manifest_sha256
    parent = json.loads((a.parent/'completed.json').read_text())
    assert parent['complete']
    source = Path(os.environ['EMFM_SOURCE_DIRECTORY'])/'docs/paper/iclr_draft'
    assert digest(source/'sections/applications.tex') == a.applications_sha256
    assert not re.search(r'\bMuSiC(?:2)?\b', (source/'sections/applications.tex').read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    target = a.output/'article'
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('build', '*.pdf', '*.svg', '*.png', '*.zip', '*.aux', '*.bbl', '*.blg', '*.synctex.gz', 'evidence-manifest.json', 'BUILD.md', 'REVIEW.md'))
    assets = {}
    for name, spec in parent['artifacts'].items():
        if not ((name.startswith('article/figure/') and Path(name).suffix in ['.pdf', '.svg', '.png']) or name == 'article/source-data.zip'):
            continue
        original = a.parent/name
        assert original.stat().st_size == spec['size'] and digest(original) == spec['sha256']
        relative = name.removeprefix('article/')
        destination = target/relative; destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination); assets[relative] = spec
    assert len(assets) == 43
    original_assets = dict(assets)
    renamed_figures = []
    display_names = None
    figure_audit = None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if a.rename_datasets:
        from music_revision.data import NAMES
        from music_revision.figures import render as render_comparisons
        from revise_iclr import render as render_learning
        display_names = NAMES
        with zipfile.ZipFile(target/'source-data.zip') as archive:
            figure_audit = render_learning(archive, target/'figure', names=display_names, learning_only=True)
            render_comparisons({}, {'efficiency': json.loads(archive.read('music-efficiency.json'))}, target/'figure', efficiency_only=True)
        renamed_figures = ['learning', 'learning-additional', 'efficiency']
        for name in renamed_figures:
            for extension in ['pdf', 'svg']:
                relative = 'figure/'+name+'.'+extension
                f = target/relative
                assets[relative] = {'size': f.stat().st_size, 'sha256': digest(f)}
    source_hashes = {str(f.relative_to(target)): digest(f) for f in target.rglob('*.tex')}
    subprocess.run([sys.executable, str(target/'compile.py'), '--tex-bin', '/data/users/xmz/em-bio/environments/manuscript-offline-build/.TinyTeX/bin/x86_64-linux'], check=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from check_iclr_revision import check_pdf
    audit = check_pdf(target)
    for relative, expected in source_hashes.items(): assert digest(target/relative) == expected
    for relative, spec in assets.items(): assert digest(target/relative) == spec['sha256']
    import fitz
    if a.rename_datasets:
        for f in (target/'figure').glob('*.pdf'):
            with fitz.open(f) as pdf:
                text = ' '.join(page.get_text() for page in pdf)
            assert not re.search(r'\b(?:GSE220605|Baron|Kang)\b', text), f.name
        assert digest(target/'source-data.zip') == original_assets['source-data.zip']['sha256']
    from PIL import Image, ImageDraw
    previews = a.output/'previews'; previews.mkdir()
    with fitz.open(target/'draft.pdf') as pdf:
        thumbs = []
        full_pages = {1, 6, 7, 8, 9, len(pdf)}
        if a.rename_datasets:
            full_pages.update({14, 18, 25, 26, 32, 34})
        figure4 = []
        for i, page in enumerate(pdf, 1):
            if 'Applications to metabolic and immune phenotypes' in re.sub(r'\s+', ' ', page.get_text()): figure4.append(i)
            if i in full_pages: page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2)).save(previews/f'page-{i:02d}.png')
            pix = page.get_pixmap(matrix=fitz.Matrix(.38, .38)); im = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
            thumb = Image.new('RGB', (255, 350), '#d9dde2'); im.thumbnail((245, 320)); thumb.paste(im, ((255-im.width)//2, 18))
            ImageDraw.Draw(thumb).text((8, 3), f'Page {i}', fill='black'); thumbs.append(thumb)
        for start in range(0, len(thumbs), 12):
            group = thumbs[start:start+12]; sheet = Image.new('RGB', (1020, 350*((len(group)+3)//4)), 'white')
            for j, thumb in enumerate(group): sheet.paste(thumb, ((j%4)*255, (j//4)*350))
            sheet.save(previews/f'contact-{start//12+1}.png')
    for name in renamed_figures:
        with fitz.open(target/'figure'/(name+'.pdf')) as pdf:
            pdf[0].get_pixmap(matrix=fitz.Matrix(1.8, 1.8)).save(previews/(name+'.png'))
    report = {'job_id': os.environ['SLURM_JOB_ID'], 'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'],
              'text_only': not a.rename_datasets, 'scientific_parent_job': parent['job_id'], 'parent_manifest_sha256': a.parent_manifest_sha256,
              'scientific_assets': assets, 'source_hashes': source_hashes, 'applications_sha256': a.applications_sha256,
              'pdf_audit': audit, 'figure4_caption_pages': figure4, 'estimator_refits': 0}
    if a.rename_datasets:
        report.update(dataset_display_names=display_names, renamed_figures=renamed_figures,
                      parent_scientific_assets=original_assets, figure_audit=figure_audit,
                      numerical_source_data_unchanged=True)
    (target/'evidence-manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    artifacts = {str(f.relative_to(a.output)): {'size': f.stat().st_size, 'sha256': digest(f)}
                 for f in a.output.rglob('*') if f.is_file() and 'build' not in f.relative_to(a.output).parts}
    completed = {'job_id': report['job_id'], 'source_commit': report['source_commit'], 'complete': True, 'artifacts': artifacts}
    (a.output/'completed.json').write_text(json.dumps(completed, indent=2)+'\n')
    with tarfile.open(a.output/'article-results.tar.gz', 'w:gz') as tar:
        for name, spec in artifacts.items():
            if parent['artifacts'].get(name) != spec: tar.add(a.output/name, arcname=name, recursive=False)
        tar.add(a.output/'completed.json', arcname='completed.json')
    archive = a.output/'article-results.tar.gz'
    (a.output/'transfer.json').write_text(json.dumps({'job_id': report['job_id'], 'source_commit': report['source_commit'],
        'sha256': digest(archive), 'size': archive.stat().st_size, 'parent_job': parent['job_id']}, indent=2))
    print('TEXT_REVISION_COMPLETE', report['job_id'], audit['pages'], 'FIGURE4', figure4, digest(target/'draft.pdf'), flush=True)


if __name__ == '__main__': main()
