import gzip
import io
import unittest
import zipfile

import numpy as np

from emfm.data.independent_mixture import read_expression_csv,read_soft_samples,read_published_xlsx,audit_expression


class IndependentMixtureTests(unittest.TestCase):
    def test_expression_exact_axes_fractional_values_and_metadata(self):
        payload=gzip.compress(b'"","pure_1","mixture_1"\n"ENSG1",1.5,2\n"ENSG2",3,4\n')
        genes,samples,values=read_expression_csv(payload)
        np.testing.assert_array_equal(values,[[1.5,3],[2,4]])
        meta=read_soft_samples(gzip.compress(b'^SAMPLE = GSM1\n!Sample_title = pure_1\n!Sample_data_processing = FPKM\n^SAMPLE = GSM2\n!Sample_title = mixture_1\n'))
        audit=audit_expression(genes,samples,values,meta)
        self.assertFalse(audit['integer_valued']);self.assertEqual(audit['ensembl_gene_ids'],2)
        with self.assertRaises(ValueError):audit_expression(genes,samples[::-1],values,{'GSM1':meta['GSM1']})
        for csv in (b',x,x\ng,1,2\n',b',x,y\ng,1\n',b',x,y\ng,1,2\ng,3,4\n',b',x,y\ng,nan,2\n'):
            with self.assertRaises(ValueError):read_expression_csv(gzip.compress(csv))

    def test_original_workbook_preserves_cell_coordinates_and_shared_strings(self):
        main='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
        relation='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as z:
            z.writestr('xl/workbook.xml',f'<workbook xmlns="{main}" xmlns:r="{relation}"><sheets><sheet name="Published" r:id="r1"/></sheets></workbook>')
            z.writestr('xl/_rels/workbook.xml.rels','<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>')
            z.writestr('xl/sharedStrings.xml',f'<sst xmlns="{main}"><si><t>Mixture1</t></si></sst>')
            z.writestr('xl/worksheets/sheet1.xml',f'<worksheet xmlns="{main}"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>0.66</v></c></row></sheetData></worksheet>')
        result=read_published_xlsx(stream.getvalue())
        self.assertEqual(result[0]['source_rows'],[{'A1':'Mixture1','B1':'0.66'}])
        missing=io.BytesIO()
        with zipfile.ZipFile(missing,'w'):pass
        with self.assertRaises(KeyError):read_published_xlsx(missing.getvalue())
