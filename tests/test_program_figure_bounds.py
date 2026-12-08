"""Rendered synthetic two-library evidence must fit the exported PDF page."""
import json
from pathlib import Path
import tempfile
import unittest

import fitz
from emfm.evaluation.paired_analysis.study import write_rows
from emfm.evaluation.program_evidence.figures import plot


class ProgramFigureBoundsTests(unittest.TestCase):
    def test_short_and_wrapped_two_library_labels_keep_headers_inside_pdf(self):
        for long in [False, True]:
            with self.subTest(long=long), tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                identity={'dataset':'kang','case_id':'donor0|ctrl'}
                (root/'case_evidence.json').write_text(json.dumps([{**identity,'program_sizes':[4,4]}]))
                write_rows(root/'source_response.tsv',[{**identity,'program':m,'type':'type0','source_donor':'donor1',
                    'log2_relative_allocation':m-.5} for m in range(2)])
                write_rows(root/'query_amplitudes.tsv',[{**identity,'program':m,'log2_amplitude':m-.5} for m in range(2)])
                write_rows(root/'heldout_response.tsv',[{**identity,'program':m,'type':'type0',
                    'log2_relative_panel_response':m-.5} for m in range(2)])
                names=['Ribosome','RNA processing','Translation']
                if long:names=[name+' with additional mechanistic details '*5 for name in names]
                terms=[{**identity,'program':m,'database':database,'term':term,'q_ORA':.01*(m+1),
                        'p_ORA':.001*(m+1),'q_expression_matched':.1*(m+1)}
                       for database in ['Reactome','KEGG_2021_Human'] for term in names for m in range(2)]
                write_rows(root/'enrichment_all.tsv',terms)
                before={p.name:p.read_bytes() for p in root.glob('*.tsv')}
                outputs=plot(root)
                self.assertEqual(len(outputs),8)
                for name in outputs:
                    if not name.endswith('.pdf'):continue
                    with fitz.open(root/name) as doc:
                        self.assertEqual(len(doc),1)
                        page=doc[0];spans=[]
                        for block in page.get_text('dict')['blocks']:
                            for line in block.get('lines',[]):spans.extend(line['spans'])
                        self.assertTrue(any('donor0' in s['text'] for s in spans))
                        for span in spans:
                            x0,y0,x1,y1=span['bbox']
                            self.assertGreaterEqual(x0,0,(name,span))
                            self.assertGreaterEqual(y0,0,(name,span))
                            self.assertLessEqual(x1,page.rect.width,(name,span))
                            self.assertLessEqual(y1,page.rect.height,(name,span))
                self.assertEqual(before,{p.name:p.read_bytes() for p in root.glob('*.tsv')})


if __name__=='__main__':unittest.main()
