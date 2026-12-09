"""Inspect rendered PDF structure and export pages for human layout review."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import fitz


def inspect_pdf(path,kind='article'):
    document=fitz.open(path);pages=[];texts=[]
    for index,page in enumerate(document):
        text=page.get_text();texts.append(text)
        figures=re.findall(r'(?m)^\s*Figure\s+(S?\d+)\.',text)
        tables=re.findall(r'(?m)^\s*Table\s+(S?\d+)\.',text)
        outside=[]
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    r=fitz.Rect(span['bbox'])
                    if span['text'].strip() and not (page.rect+(-1,-1,1,1)).contains(r):
                        outside.append({'text':span['text'],'bbox':list(r)})
        pages.append({'page':index+1,'words':len(page.get_text('words')),
                      'figure_captions':figures,'table_captions':tables,
                      'outside_text':outside,
                      'float_count_pass':len(figures)<=2 and len(tables)<=2})
    full='\n'.join(texts);tail=full[full.rfind('References'):]
    labels=re.findall(r'(?m)^\s*(\d{1,3})\.\s*[A-Z]',tail)
    return {'file':str(Path(path).resolve()),'kind':kind,'pages':pages,
            'page_count':len(document),'all_text_within_page':all(not p['outside_text'] for p in pages),
            'main_float_count_pass':all(p['float_count_pass'] for p in pages),
            'replacement_glyphs':full.count('\ufffd'),
            'unresolved_double_question':full.count('??'),
            'reference_number_labels':labels,
            'extracted_reference_count':len(set(labels)) if kind=='article' else None}


def main():
    p=argparse.ArgumentParser();p.add_argument('--pdf',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--kind',choices=['article','supplement','gallery'],default='article');p.add_argument('--pdftoppm');p.add_argument('--expected-references',type=int);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    result=inspect_pdf(a.pdf,a.kind)
    (a.output/'review.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if a.pdftoppm:
        subprocess.run([a.pdftoppm,'-r','135','-png',str(a.pdf),str(a.output/'page')],check=True)
    else:
        with fitz.open(a.pdf) as pdf:
            for i,page in enumerate(pdf):page.get_pixmap(matrix=fitz.Matrix(1.875,1.875)).save(a.output/('page-'+str(i+1)+'.png'))
    if not result['all_text_within_page'] or result['replacement_glyphs'] or result['unresolved_double_question']:
        raise ValueError('PDF text-bound/glyph/reference review failed; inspect review.json')
    if a.kind=='article' and not result['main_float_count_pass']:raise ValueError('Main page exceeds figure/table count')
    if a.expected_references and result['extracted_reference_count']!=a.expected_references:raise ValueError('Extracted reference count differs; inspect actual bibliography')
    print('PDF_STRUCTURE_AND_PAGE_EXPORT_PASS',result['page_count'],'pages')


if __name__=='__main__':main()
