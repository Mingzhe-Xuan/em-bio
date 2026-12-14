"""Extend appendix-only paired sensitivity and compile from saved predictions."""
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
from paired_revision.analysis import digest, tsv, encode, load_primary, evaluate, table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['parent', 'input', 'dssc-root', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--parent-manifest-sha256', required=True)
    a = p.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('EMFM_SOURCE_DIRECTORY')
    source_root = Path(os.environ['EMFM_SOURCE_DIRECTORY'])
    source = source_root / 'docs/paper/iclr_draft'
    assert digest(a.parent / 'completed.json') == a.parent_manifest_sha256
    parent = json.loads((a.parent / 'completed.json').read_text())
    assert parent['complete']
    for name, spec in parent['artifacts'].items():
        if name.startswith('article/'):
            f = a.parent / name
            assert f.stat().st_size == spec['size'] and digest(f) == spec['sha256']
    changed_tex = []
    for f in source.rglob('*.tex'):
        relative = f.relative_to(source)
        old = a.parent / 'article' / relative
        if old.exists() and f.read_bytes().replace(b'\r\n', b'\n') != old.read_bytes().replace(b'\r\n', b'\n'):
            changed_tex.append(relative.as_posix())
    assert set(changed_tex) <= {'sections/appendix.tex', 'tables/music-paired.tex'}, changed_tex
    a.output.mkdir(parents=True, exist_ok=False)
    target = a.output / 'article'
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(
        'build', '*.pdf', '*.svg', '*.png', '*.zip', '*.aux', '*.bbl', '*.blg',
        '*.synctex.gz', 'evidence-manifest.json', 'BUILD.md', 'REVIEW.md'))
    figures = {}
    for name, spec in parent['artifacts'].items():
        if name.startswith('article/figure/') and Path(name).suffix in ['.pdf', '.svg', '.png']:
            relative = name.removeprefix('article/')
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.parent / name, destination)
            figures[relative] = spec
    assert len(figures) == 42
    with zipfile.ZipFile(a.parent / 'article/source-data.zip') as original:
        rows, canonical, provenance = load_primary(original, a.input, a.dssc_root, Path.cwd(), source_root)
        results, replay, draws = evaluate(rows, canonical, tsv(original.read('main-results.tsv')))
        report = {'kind': 'fixed_prediction_cluster_weight_sensitivity',
                  'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'],
                  'job_id': os.environ['SLURM_JOB_ID'], 'repeats': 2000,
                  'comparisons': results, 'main_score_replay': replay,
                  'DSSC_primary_prediction_provenance': provenance,
                  'MuSiC_primary_seed': 20261214, 'DSSC_primary_initialization': 1,
                  'reference_and_calibration_refitted': False, 'nominal_confidence_interval': False,
                  'main_archive_sha256': digest(a.parent / 'article/source-data.zip')}
        buffer = io.BytesIO()
        import numpy as np
        np.savez_compressed(buffer, **draws)
        new_members = {'paired-main-effects.json': (json.dumps(report, indent=2) + '\n').encode(),
                       'paired-main-effects.tsv': encode(results),
                       'paired-main-primary-predictions.tsv': encode(rows),
                       'paired-main-cluster-draws.npz': buffer.getvalue()}
        with zipfile.ZipFile(target / 'source-data.zip', 'w', compression=zipfile.ZIP_DEFLATED) as output:
            for info in original.infolist():
                assert info.filename not in new_members
                output.writestr(info, original.read(info.filename))
            for name, raw in new_members.items():
                output.writestr(name, raw)
        with zipfile.ZipFile(target / 'source-data.zip') as output:
            assert set(output.namelist()) == set(original.namelist()) | set(new_members)
            assert all(original.read(n) == output.read(n) for n in original.namelist())
        (target / 'tables/music-paired.tex').write_text(table(results), encoding='utf-8')
    source_hashes = {str(f.relative_to(target)): digest(f) for f in target.rglob('*.tex')}
    assert len(results) == 36 and len(replay) == 39
    subprocess.run([sys.executable, str(target / 'compile.py'), '--tex-bin',
                    '/data/users/xmz/em-bio/environments/manuscript-offline-build/.TinyTeX/bin/x86_64-linux'], check=True)
    from check_iclr_revision import check_pdf
    pdf_audit = check_pdf(target)
    import fitz
    from PIL import Image, ImageDraw
    previews = a.output / 'previews'
    previews.mkdir()
    paired_pages = []
    with fitz.open(target / 'draft.pdf') as pdf, fitz.open(a.parent / 'article/draft.pdf') as old:
        for i in range(8):
            assert pdf[i].get_text() == old[i].get_text(), ('Body text changed', i + 1)
            assert pdf[i].get_pixmap().samples == old[i].get_pixmap().samples, ('Body render changed', i + 1)
        thumbs = []
        for i, page in enumerate(pdf, 1):
            if 'Paired main-task error sensitivity for all baselines' in ' '.join(page.get_text().split()):
                paired_pages.append(i)
            pix = page.get_pixmap(matrix=fitz.Matrix(.38, .38))
            im = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
            thumb = Image.new('RGB', (255, 350), '#d9dde2')
            im.thumbnail((245, 320))
            thumb.paste(im, ((255-im.width)//2, 18))
            ImageDraw.Draw(thumb).text((8, 3), f'Page {i}', fill='black')
            thumbs.append(thumb)
        assert len(paired_pages) == 1, paired_pages
        for i in {1, 8, 9, len(pdf), *[j for i in paired_pages for j in [i-1, i, i+1] if 0 < j <= len(pdf)]}:
            pdf[i-1].get_pixmap(matrix=fitz.Matrix(1.6, 1.6)).save(previews / f'page-{i:02d}.png')
        for start in range(0, len(thumbs), 12):
            group = thumbs[start:start+12]
            sheet = Image.new('RGB', (1020, 350*((len(group)+3)//4)), 'white')
            for j, thumb in enumerate(group):
                sheet.paste(thumb, ((j%4)*255, (j//4)*350))
            sheet.save(previews / f'contact-{start//12+1}.png')
    for relative, expected in source_hashes.items():
        assert digest(target / relative) == expected
    for relative, expected in figures.items():
        assert digest(target / relative) == expected['sha256']
    evidence = {'job_id': os.environ['SLURM_JOB_ID'], 'source_commit': os.environ['EMFM_JOB_SOURCE_COMMIT'],
                'scientific_parent_job': parent['job_id'], 'parent_manifest_sha256': a.parent_manifest_sha256,
                'source_hashes': source_hashes, 'scientific_figures': figures,
                'pdf_audit': pdf_audit, 'paired_table_pages': paired_pages,
                'main_pages_byte_identical_render': list(range(1, 9)),
                'unchanged_source_data_members': len(original.namelist()),
                'new_source_data_members': list(new_members), 'paired_comparisons': 36,
                'main_scores_replayed': 39, 'estimator_refits': 0, 'appendix_only': True}
    (target / 'evidence-manifest.json').write_text(json.dumps(evidence, indent=2) + '\n')
    artifacts = {str(f.relative_to(a.output)): {'size': f.stat().st_size, 'sha256': digest(f)}
                 for f in a.output.rglob('*') if f.is_file() and 'build' not in f.relative_to(a.output).parts}
    completed = {'job_id': evidence['job_id'], 'source_commit': evidence['source_commit'],
                 'complete': True, 'artifacts': artifacts}
    (a.output / 'completed.json').write_text(json.dumps(completed, indent=2) + '\n')
    with tarfile.open(a.output / 'article-results.tar.gz', 'w:gz') as archive:
        for name, spec in artifacts.items():
            if parent['artifacts'].get(name) != spec:
                archive.add(a.output / name, arcname=name, recursive=False)
        archive.add(a.output / 'completed.json', arcname='completed.json')
    archive = a.output / 'article-results.tar.gz'
    (a.output / 'transfer.json').write_text(json.dumps({'job_id': evidence['job_id'],
        'source_commit': evidence['source_commit'], 'parent_job': parent['job_id'],
        'size': archive.stat().st_size, 'sha256': digest(archive)}, indent=2))
    print('PAIRED_APPENDIX_COMPLETE', evidence['job_id'], pdf_audit['pages'], paired_pages, flush=True)


if __name__ == '__main__':
    main()
