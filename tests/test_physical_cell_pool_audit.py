"""Only tiny synthetic CSV/RDS fixtures; no biological data parsed locally."""
import csv
from pathlib import Path
import subprocess
import tempfile
import unittest


class PhysicalPoolAuditTests(unittest.TestCase):
    def test_base_r_retains_all_wells_and_preamble_and_metadata_axes(self):
        r=Path('F:/R-language/R-4.5.2/bin/Rscript.exe')
        self.assertTrue(r.exists(), 'Previously recorded base R required for this fixture check')
        script=Path(__file__).resolve().parents[1]/'scripts/physical_cell_pool/audit.R'
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);inputs=root/'inputs';output=root/'report';inputs.mkdir()
            wells=[letter+str(number).zfill(2) for letter in 'ABCDEFGH' for number in range(1,13)]
            for plate in (7,8):
                with (inputs/f'plate{plate}.csv').open('w',newline='') as f:
                    if plate==8:f.write('Pipeline Name,test\n'+'metadata,value\n'*9)
                    writer=csv.writer(f);writer.writerow(['Gene',*wells])
                    writer.writerow(['g1',*[0 if i<4 else plate-6 for i in range(96)]])
                    writer.writerow(['g2',*[0 if i<4 else 2*(plate-6) for i in range(96)]])
            code='saveRDS(data.frame(Plate=rep(c("Plate07","Plate08"),each=96),Wells=rep(c('+','.join('"'+w+'"' for w in wells)+'),2)),commandArgs(TRUE)[1])'
            subprocess.run([str(r),'-e',code,str(inputs/'metadata.rds')],check=True,capture_output=True)
            subprocess.run([str(r),str(script),str(inputs),str(output)],check=True,capture_output=True)
            with (output/'all-wells.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),192)
            self.assertTrue(all(v['filtered']=='FALSE' for v in rows))
            self.assertEqual(sum(float(v['total_umi'])==0 for v in rows),8)
            self.assertTrue(all(float(v['total_umi']) in (0,3,6) for v in rows))
            with (output/'metadata-axis-match.csv').open() as f:axes=list(csv.DictReader(f))
            self.assertTrue(all(v['matched_wells']=='96' and v['duplicate_metadata_wells']=='0' for v in axes))
            with (output/'plate8-dimensions.csv').open() as f:dimensions=list(csv.DictReader(f))
            self.assertEqual(dimensions[0]['preamble_lines_skipped'],'10')
            (inputs/'plate8.csv').write_text('Gene,A01\ng1,1\n')
            invalid=subprocess.run([str(r),str(script),str(inputs),str(root/'bad')],capture_output=True,text=True)
            self.assertNotEqual(invalid.returncode,0)
            self.assertIn('96 well columns',invalid.stderr)
