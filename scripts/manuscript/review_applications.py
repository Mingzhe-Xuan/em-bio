"""Slurm-only structural and visual review bundle for both application editions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['mdpi','iclr','figures','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Production PDF review requires Slurm')
    import fitz
    from PIL import Image,ImageDraw
    from review import inspect_pdf
    if a.output.exists():raise ValueError('A fresh review output is required')
    a.output.mkdir(parents=True)
    parents={}
    for label,directory,file in [('mdpi',a.mdpi,'build-status.json'),('iclr',a.iclr,'build-status.json'),('figures',a.figures,'completed.json')]:
        data=(directory/file).read_bytes();done=json.loads(data)
        assert done['complete'];parents[label]=hashlib.sha256(data).hexdigest()
        for name,item in done['artifacts'].items():
            raw=(directory/name).read_bytes();assert len(raw)==item['size'] and hashlib.sha256(raw).hexdigest()==item['sha256']
    ir=json.loads((a.iclr/'compile-receipt.json').read_text())
    mr=json.loads((a.mdpi/'compile-receipt.json').read_text())
    assert ir['main_pages']<=9 and ir['reference_count']==55
    with zipfile.ZipFile(a.mdpi/'cspa-manuscript-source.zip') as archive:
        expected={}
        for target,name in [('manuscript-nature','manuscript.tex'),('manuscript-icml-figures','manuscript.tex'),('supporting-information','supporting-information.tex')]:
            text=archive.read(name).decode('utf-8')
            keys={key.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}',text) for key in group.split(',')}
            assert set(mr['targets'][target]['reference_keys'])==keys,(target,keys,mr['targets'][target]['reference_keys'])
            expected[target]=len(keys)
    assert expected['manuscript-nature']==expected['manuscript-icml-figures']==55
    inputs=[('nature',a.mdpi/'manuscript-nature.pdf','article'),
            ('icml',a.mdpi/'manuscript-icml-figures.pdf','article'),
            ('support',a.mdpi/'supporting-information.pdf','supplement'),
            ('iclr',a.iclr/'cspa-iclr2027.pdf','supplement'),
            ('nature-applications',a.figures/'nature-application-gallery.pdf','gallery'),
            ('icml-applications',a.figures/'icml-application-gallery.pdf','gallery')]
    reports={};contacts=[];focus=[]
    for label,pdf,kind in inputs:
        report=inspect_pdf(pdf,kind);reports[label]=report
        assert report['all_text_within_page'] and report['replacement_glyphs']==0 and report['unresolved_double_question']==0,(label,report)
        if kind=='article':assert report['main_float_count_pass'] and report['extracted_reference_count']==55,(label,report)
        if label=='support':assert len(set(report['reference_number_labels']))==expected['supporting-information']
        with fitz.open(pdf) as doc:
            pages=[]
            for i,page in enumerate(doc):
                image=page.get_pixmap(matrix=fitz.Matrix(1.55,1.55),alpha=False)
                target=a.output/(label+'-page-'+str(i+1)+'.png');image.save(target)
                pages.append((target,i+1))
                text=page.get_text()
                if ('Biological Applications in Human Blood' in text
                        or 'Biological Application Protocols' in text
                        or 'application' in label):focus.append(target.name)
            for start in range(0,len(pages),6):
                sheet=Image.new('RGB',(960,1940),'#e8e8e8');draw=ImageDraw.Draw(sheet)
                for j,(path,number) in enumerate(pages[start:start+6]):
                    image=Image.open(path).convert('RGB');image.thumbnail((460,605))
                    x=(j%2)*480+(480-image.width)//2;y=(j//2)*645+24
                    sheet.paste(image,(x,y));draw.text(((j%2)*480+12,(j//2)*645+5),label+' / '+str(number),fill='black')
                target=a.output/(label+'-contact-'+str(start//6+1)+'.jpg');sheet.save(target,quality=90);contacts.append(target.name)
    result={'complete':True,'job_id':os.environ['SLURM_JOB_ID'],'source_commit':os.environ['EMFM_JOB_SOURCE_COMMIT'],
            'main_pages':ir['main_pages'],'references':55,'references_by_mdpi_target':expected,'parents':parents,'reports':reports,
            'contact_sheets':contacts,'focus_pages':focus,'visual_review_pending':True}
    (a.output/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    result['artifacts']={p.name:{'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in a.output.iterdir() if p.is_file()}
    (a.output/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PDF_STRUCTURE_REFERENCES_PAGE_EXPORT_PASS',sum(r['page_count'] for r in reports.values()),'pages')


if __name__=='__main__':main()
