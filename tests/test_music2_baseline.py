import hashlib,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.music2_baseline.contracts import validate_reference,state_roles,source_rna_readout,ordered_predictions
from emfm.evaluation.music2_baseline.native import verify_author
from emfm.evaluation.music2_baseline.study import actual_auxiliary
from scipy import sparse
from emfm.evaluation.music2_baseline.recovery import known_export_failure

class Music2Contracts(unittest.TestCase):
    def test_only_known_completed_fit_export_error_is_recoverable(self):
        known='RuntimeError: Native music2 failed: Error in writeLines(result$DE.genes, file.path(folder, "removed-genes.txt")) :\n can only write character objects'
        self.assertTrue(known_export_failure(known))
        for other in ['nnls failed','can only write character objects','Error in writeLines: removed-genes.txt',
                      'Error in writeLines(result$DE.genes, file.path(folder, "removed-genes.txt")) : permission denied']:
            self.assertFalse(known_export_failure(other))
    def test_actual_donors_and_whole_exclusion(self):
        self.assertTrue(validate_reference([0,0,1,1],['a','b','a','b'],2,'q'))
        with self.assertRaises(ValueError):validate_reference([0,0,1,1],['a','q','a','q'],2,'q')
        with self.assertRaises(ValueError):validate_reference([0,0,1,1],['a','a','a','a'],2)
        with self.assertRaises(ValueError):validate_reference([0,0,1],['a','b','a'],2)
    def test_roles_preserve_actual_complete_grid(self):
        rows=[{'strength':s} for s in [0,.25,.5,.75,1] for i in range(5)]
        roles=state_roles(rows);self.assertEqual(sum(roles=='control'),5);self.assertEqual(sum(roles=='case'),20)
        with self.assertRaises(ValueError):state_roles(rows[:-1])
        with self.assertRaises(ValueError):state_roles([{'strength':0}]*25)
    def test_rna_conversion_and_scale(self):
        p=np.array([[.5,.5],[1.,0.]])
        np.testing.assert_allclose(source_rna_readout(p,[2,1]),[[2/3,1/3],[1,0]])
        np.testing.assert_array_equal(source_rna_readout(p,[2,1]),source_rna_readout(p,[20,10]))
        for mass in [[0,1],[-1,1],[1,float('nan')],[1]]:
            with self.assertRaises(ValueError):source_rna_readout(p,mass)
        with self.assertRaises(ValueError):source_rna_readout([[.1,.1]],[1,2])
    def test_complete_query_order_no_subset(self):
        np.testing.assert_array_equal(ordered_predictions([[1,0],[0,1]],['b','a'],['a','b']),[[0,1],[1,0]])
        with self.assertRaises(ValueError):ordered_predictions([[1,0]],['a'],['a','b'])
        with self.assertRaises(ValueError):ordered_predictions([[1,0],[0,1]],['a','a'],['a','b'])
    def test_author_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'R').mkdir();(root/'R/test.R').write_bytes(b'unchanged')
            plan={'files':{'R/test.R':{'size':9,'sha256':hashlib.sha256(b'unchanged').hexdigest()}}}
            verify_author(root,plan)
            (root/'R/test.R').write_bytes(b'patched!!')
            with self.assertRaises(ValueError):verify_author(root,plan)
    def test_actual_auxiliary_pools_no_new_query(self):
        x=sparse.csr_matrix([[2,1],[1,2],[3,1],[1,3]])
        y,ids,roles,totals=actual_auxiliary(x,[0,0,1,1],['a','b','a','b'],{'a':[2,3],'b':[4,1]},['a','b'],100)
        self.assertEqual(y.shape,(4,2));self.assertEqual(roles,['control','control','case','case'])
        np.testing.assert_allclose(y.sum(1),100)
        np.testing.assert_allclose(y[0],[500/7,200/7])
        self.assertEqual(totals,[7.,7.,5.,5.])
        with self.assertRaises(ValueError):actual_auxiliary(x,[0,0,1,1],['a','b','a','b'],{'a':[2,3]},['a','b'],100)

if __name__=='__main__':unittest.main()
