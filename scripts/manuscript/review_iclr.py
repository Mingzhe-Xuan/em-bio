"""Check the ICLR PDF against its compiled bibliography and editable inputs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import fitz


def compact(text):
    return re.sub('[^a-z0-9]', '', unicodedata.normalize('NFKD', text).lower())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pdftoppm')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = json.loads(args.receipt.read_text())
    bib = (args.source / 'references.bib').read_text(encoding='utf-8')
    keys = re.findall(r'@\w+\{([^,]+),', bib)
    assert 1 <= receipt['main_pages'] <= 9
    assert len(keys) == len(set(keys)) == receipt['reference_count']
    assert set(keys) == set(receipt['reference_keys'])
    assert hashlib.sha256(args.pdf.read_bytes()).hexdigest() == receipt['pdf_sha256']
    spec = importlib.util.spec_from_file_location('base_review', Path(__file__).with_name('review.py'))
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result = module.inspect_pdf(args.pdf, 'supplement')
    assert result['all_text_within_page'] and not result['replacement_glyphs'] and not result['unresolved_double_question']
    with fitz.open(args.pdf) as pdf:
        texts = [p.get_text() for p in pdf]
        main_pages = []
        for i, text in enumerate(texts[:receipt['main_pages']]):
            figures = re.findall(r'(?m)^\s*Figure\s+(\d+)[:.]', text)
            tables = re.findall(r'(?m)^\s*Table\s+(\d+)[:.]', text)
            assert len(figures) <= 2 and len(tables) <= 2
            main_pages.append({'page': i+1, 'figures': figures, 'tables': tables})
        assert {f for page in main_pages for f in page['figures']} == {'1', '2', '3'}
        assert {t for page in main_pages for t in page['tables']} == {'1'}
    text = '\n'.join(texts)
    start = re.search(r'(?im)^\s*references\s*$', text)
    assert start, 'Rendered bibliography heading not found'
    end = text.find('Likelihood Derivations and Implementation', start.end())
    rendered_references = compact(text[start.end():end if end >= 0 else None])
    bib = (args.source / 'references.bib').read_text(encoding='utf-8')
    titles = re.findall(r'(?m)^\s*title\s*=\s*\{\{(.*?)\}\}', bib)
    missing = [t for t in titles if compact(t) not in rendered_references]
    result.update(main_pages=receipt['main_pages'], main_float_counts=main_pages,
                  compiled_reference_count=receipt['reference_count'],
                  rendered_reference_titles=len(titles)-len(missing), missing_reference_titles=missing)
    (args.output / 'review.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    if args.pdftoppm:
        subprocess.run([args.pdftoppm, '-r', '135', '-png', str(args.pdf), str(args.output / 'page')], check=True)
    else:
        with fitz.open(args.pdf) as pdf:
            for i, page in enumerate(pdf):page.get_pixmap(matrix=fitz.Matrix(1.875, 1.875)).save(args.output / ('page-'+str(i+1)+'.png'))
    assert len(titles) == len(keys) and not missing, missing
    print('ICLR_PDF_BOUNDS_CITATIONS_PAGE_LIMIT_AND_RENDER_PASS',result['page_count'],'pages',receipt['main_pages'],'main')


if __name__ == '__main__':main()
