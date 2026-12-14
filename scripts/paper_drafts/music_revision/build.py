"""Compile the current editable article and its extended saved-result figures."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from music_revision.data import digest, load_inputs, write_tables
from music_revision.check import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--assets-sha256', required=True)
    parser.add_argument('--music', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--donor-layout-parent', type=Path)
    parser.add_argument('--comparison-parent', type=Path)
    parser.add_argument('--parent-manifest-sha256')
    parser.add_argument('--input', type=Path, default=Path('/data/users/xmz/em-bio/runs/external-baseline-inputs/original-four-benchmarks-v1'))
    a = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('EMFM_JOB_SOURCE_COMMIT')
    assert digest(a.assets.read_bytes()) == a.assets_sha256
    repository = Path.cwd(); source = Path(os.environ['EMFM_SOURCE_DIRECTORY']) / 'docs/paper/iclr_draft'
    a.output.mkdir(parents=True, exist_ok=False); target = a.output / 'article'
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('build', '*.pdf', '*.svg', '*.png', '*.zip', '*.aux', '*.bbl', '*.blg', '*.synctex.gz', 'evidence-manifest.json'))
    exported, legacy, figures, collection, manifest = load_inputs(a.assets, a.music)
    original = exported.copy()
    (target / 'figure').mkdir(exist_ok=True)
    for name, raw in figures.items(): (target / 'figure' / name).write_bytes(raw)
    write_tables(exported, legacy, collection, target)
    from music_revision.diagnostics import export
    replay = export(exported, collection, repository, a.input)
    from music_revision.figures import render
    changed = render(exported, collection, target / 'figure')
    parent_manifest = None
    if a.donor_layout_parent:
        parent = a.donor_layout_parent
        assert a.parent_manifest_sha256 and digest((parent/'completed.json').read_bytes()) == a.parent_manifest_sha256
        parent_manifest = json.loads((parent/'completed.json').read_text())
        assert parent_manifest['complete'] and parent_manifest['job_id'] == '4805'
        for name, spec in parent_manifest['artifacts'].items():
            raw = (parent/name).read_bytes()
            assert len(raw) == spec['size'] and digest(raw) == spec['sha256'], name
        with zipfile.ZipFile(parent/'article/source-data.zip') as z:
            assert set(z.namelist()) == set(exported)
            assert all(z.read(name) == raw for name,raw in exported.items())
        for name in changed:
            if name == 'state-donors': continue
            for extension in ['pdf', 'svg']:
                shutil.copyfile(parent/'article/figure'/(name+'.'+extension), target/'figure'/(name+'.'+extension))
    if a.comparison_parent:
        assert not a.donor_layout_parent
        parent = a.comparison_parent
        assert a.parent_manifest_sha256 and digest((parent/'completed.json').read_bytes()) == a.parent_manifest_sha256
        parent_manifest = json.loads((parent/'completed.json').read_text())
        assert parent_manifest['complete']
        for name,spec in parent_manifest['artifacts'].items():
            raw = (parent/name).read_bytes()
            assert len(raw) == spec['size'] and digest(raw) == spec['sha256'], name
    with zipfile.ZipFile(target / 'source-data.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name, raw in exported.items(): z.writestr(name, raw)
    if a.donor_layout_parent:
        shutil.copyfile(a.donor_layout_parent/'article/source-data.zip', target/'source-data.zip')
    validation = check(target, exported, original, collection)
    tex_bin = Path('/data/users/xmz/em-bio/environments/manuscript-offline-build/.TinyTeX/bin/x86_64-linux')
    subprocess.run([sys.executable, str(target / 'compile.py'), '--tex-bin', str(tex_bin)], check=True)
    from check_iclr_revision import check_pdf
    pdf_audit = check_pdf(target)
    import fitz
    from PIL import Image, ImageDraw
    previews = a.output / 'previews'; previews.mkdir()
    with fitz.open(target / 'draft.pdf') as pdf:
        thumbs = []
        for i, page in enumerate(pdf):
            page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2)).save(previews / f'page-{i+1:02d}.png')
            pix = page.get_pixmap(matrix=fitz.Matrix(.38, .38))
            im = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
            thumb = Image.new('RGB', (255, 350), '#d9dde2'); im.thumbnail((245, 320))
            thumb.paste(im, ((255-im.width)//2, 18)); ImageDraw.Draw(thumb).text((8, 3), f'Page {i+1}', fill='black'); thumbs.append(thumb)
        for start in range(0, len(thumbs), 12):
            group = thumbs[start:start+12]; sheet = Image.new('RGB', (1020, 350*((len(group)+3)//4)), 'white')
            for j, thumb in enumerate(group): sheet.paste(thumb, ((j%4)*255, (j//4)*350))
            sheet.save(previews / f'contact-{start//12+1}.png')
    for name in changed:
        with fitz.open(target / 'figure' / (name + '.pdf')) as pdf:
            pdf[0].get_pixmap(matrix=fitz.Matrix(1.8, 1.8)).save(previews / (name + '.png'))
    report = {'job_id': os.environ['SLURM_JOB_ID'], 'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'],
              'assets_sha256': a.assets_sha256, 'music_package_sha256': digest((a.music/'collection-results.tar.gz').read_bytes()),
              'legacy_source_manifest': manifest, 'validation': validation, 'pdf_audit': pdf_audit,
              'changed_figures': changed, 'diagnostic_replay': replay, 'estimator_refits': 0}
    if a.donor_layout_parent:
        report.update(layout_parent_job=parent_manifest['job_id'], layout_parent_manifest_sha256=a.parent_manifest_sha256,
                      refreshed_figures=['state-donors'], other_figures_reused_exactly=True)
    if a.comparison_parent:
        report.update(comparison_parent_job=parent_manifest['job_id'], comparison_parent_manifest_sha256=a.parent_manifest_sha256,
                      main_inference_seed=20261214, clinical_inference_seed=20261214)
    (target / 'music-integration.json').write_text(json.dumps(report, indent=2) + '\n')
    evidence = {'source_commit': report['source_commit'], 'job_id': report['job_id'],
                'inputs': {'assets_sha256': a.assets_sha256, 'music_package_sha256': report['music_package_sha256']},
                'numerical_validation': validation, 'pdf_audit': pdf_audit,
                'artifacts': {str(p.relative_to(target)): {'size': p.stat().st_size, 'sha256': digest(p.read_bytes())}
                              for p in target.rglob('*') if p.is_file() and 'build' not in p.relative_to(target).parts}}
    (target / 'evidence-manifest.json').write_text(json.dumps(evidence, indent=2) + '\n')
    artifacts = {str(p.relative_to(a.output)): {'size': p.stat().st_size, 'sha256': digest(p.read_bytes())}
                 for p in a.output.rglob('*') if p.is_file() and 'build' not in p.relative_to(a.output).parts}
    completed = {**{k: report[k] for k in ['job_id', 'source_commit']}, 'complete': True, 'artifacts': artifacts}
    (a.output / 'completed.json').write_text(json.dumps(completed, indent=2) + '\n')
    with tarfile.open(a.output / 'article-results.tar.gz', 'w:gz') as archive:
        needed = [name for name,spec in artifacts.items() if not parent_manifest or parent_manifest['artifacts'].get(name) != spec]
        for name in [*needed, 'completed.json']: archive.add(a.output / name, arcname=name, recursive=False)
    transfer = a.output / 'article-results.tar.gz'
    (a.output / 'transfer.json').write_text(json.dumps({'sha256': digest(transfer.read_bytes()), 'size': transfer.stat().st_size,
                                                      'source_commit': report['source_commit'], 'job_id': report['job_id'],
                                                      'parent_job': parent_manifest['job_id'] if parent_manifest else None}, indent=2))
    print('MUSIC_ARTICLE_COMPLETE', report['job_id'], pdf_audit['pages'], digest((target/'draft.pdf').read_bytes()), flush=True)


if __name__ == '__main__': main()
