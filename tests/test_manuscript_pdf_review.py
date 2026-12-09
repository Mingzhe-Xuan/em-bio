import importlib.util
from pathlib import Path
import tempfile
import unittest
try:
    import fitz
except ImportError:
    fitz=None

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('review',ROOT/'scripts/manuscript/review.py')
review=importlib.util.module_from_spec(spec)
if fitz is not None:spec.loader.exec_module(review)

@unittest.skipUnless(fitz is not None,'Install the declared manuscript extra for PDF review tests')
class PdfReviewTests(unittest.TestCase):
    def test_actual_pdf_caption_limit_and_bibliography_labels(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
            path=Path(folder)/'synthetic.pdf';d=fitz.open();p=d.new_page()
            p.insert_text((40,50),'Figure 1. Synthetic panel')
            p.insert_text((40,80),'Figure 2. Synthetic panel')
            p.insert_text((40,110),'Figure 3. Synthetic panel')
            p.insert_text((40,150),'References\n1. Author A. Example.\n2. Author B. Example.')
            d.save(path);d.close();r=review.inspect_pdf(path)
            self.assertFalse(r['main_float_count_pass']);self.assertEqual(r['extracted_reference_count'],2)
            self.assertTrue(r['all_text_within_page'])

    def test_actual_pdf_bounds_and_unresolved_citation_detection(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
            path=Path(folder)/'synthetic.pdf';d=fitz.open();p=d.new_page(width=200,height=200)
            p.insert_text((5,4),'Clipped heading');p.insert_text((10,40),'Citation ??')
            d.save(path);d.close();r=review.inspect_pdf(path)
            self.assertFalse(r['all_text_within_page']);self.assertEqual(r['unresolved_double_question'],1)

if __name__=='__main__':unittest.main()
