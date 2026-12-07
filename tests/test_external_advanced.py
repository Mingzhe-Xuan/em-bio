import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import shutil
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.advanced import reference_moments,rna_readout,grouped_reference,infer,NativeReadoutError,mead_reference


class AdvancedExternalTest(unittest.TestCase):
    def test_native_weighted_mead_does_not_invent_biological_donors(self):
        with self.assertRaisesRegex(ValueError,'biological donor'):
            infer('mead-native-weighted','author','Rscript',np.array([[10.,20.]]),np.eye(2),
                  sparse.eye(4,2,format='csr'),np.array([0,0,1,1]),1,
                  {'dataset':'cellbench','source_groups':np.array(['a','b','c','d'])})
    def test_mead_real_donor_covariance_and_technical_diagonal_have_distinct_units(self):
        x=sparse.csr_matrix([[9,1],[1,9],[7,3],[3,7]])
        types=np.array([0,1,0,1]);groups=np.array(['a','a','b','b'])
        mean,cov,detail=mead_reference(x,types,groups,2,True)
        np.testing.assert_allclose(mean,[[.8,.2],[.2,.8]])
        np.testing.assert_allclose(cov,[[.01,-.01,-.01,.01],[.01,-.01,-.01,.01]],atol=1e-15)
        _,diagonal,detail=mead_reference(x,types,groups,2,False)
        self.assertEqual(diagonal.shape,(2,2));np.testing.assert_allclose(diagonal,.01)
        with self.assertRaises(ValueError):mead_reference(x,types,['a','b','c','d'],2,True)

    def test_unedited_mead_core_tiny_real_r_call(self):
        from emfm.evaluation.external_baselines.providers import Provider
        rscript=shutil.which('Rscript')
        if not rscript:self.skipTest('Local R unavailable; integration remains Slurm-only')
        x=sparse.csr_matrix([[9,1],[1,9],[7,3],[3,7]])
        provider=Provider('mead-core','cache/external-baselines/author-sources','unused',rscript)
        q,flags,detail,_=provider.infer(np.array([[50.,50.]]),np.array([[.8,.2],[.2,.8]]),x,np.array([0,1,0,1]),1,
            {'dataset':'kang','source_groups':np.array(['a','a','b','b'])})
        np.testing.assert_allclose(q,[[.5,.5]],atol=1e-12);self.assertTrue(flags.all())
        self.assertIn('MEAD_est',detail['scope'])
    def test_raw_moments_match_actual_rows_not_donor_pseudoreplication(self):
        x=np.array([[2.,0,1],[4,0,3],[1,8,1],[1,4,3]])
        mean,var,n=reference_moments(sparse.csr_matrix(x),[0,0,1,1],2)
        np.testing.assert_allclose(mean,np.column_stack([x[:2].mean(0),x[2:].mean(0)]))
        np.testing.assert_allclose(var,np.column_stack([x[:2].var(0),x[2:].var(0)]))
        np.testing.assert_array_equal(n,[[2,2]])
        with self.assertRaises(ValueError):reference_moments(sparse.eye(2),[0,1],2)

    def test_rna_unit_conversion_uses_mass_not_cell_fraction(self):
        np.testing.assert_allclose(rna_readout([[.5,.5]],[2,1]),[[2/3,1/3]])
        np.testing.assert_allclose(rna_readout([[.5,.5],[.5,.5]],[[2,1],[1,2]]),[[2/3,1/3],[1/3,2/3]])
        with self.assertRaises(ValueError):rna_readout([[.5,.5]],[0,1])

    def test_ragged_real_reference_groups_never_padded_or_matched(self):
        x=sparse.csr_matrix([[1,2],[3,4],[5,6],[7,8]])
        result,types=grouped_reference(x,np.array([0,0,0,1]),['a','a','b','c'],2)
        np.testing.assert_array_equal(result.toarray(),[[4,6],[5,6],[7,8]])
        np.testing.assert_array_equal(types,[0,0,1])

    def test_relative_native_coefficients_retained_before_readout_rejection(self):
        def run(command,**kwargs):
            from subprocess import CompletedProcess
            p=Path(command[5]);np.savetxt(p/'native.tsv',[[-.2,.8]])
            np.savetxt(p/'output.tsv',[[-.2,.8]],delimiter='\t');np.savetxt(p/'codes.tsv',[1])
            return CompletedProcess(command,0,'','')
        with patch('emfm.evaluation.external_baselines.advanced.subprocess.run',run):
            with self.assertRaises(NativeReadoutError) as context:
                infer('dcq-relative','author','Rscript',np.array([[10.,20.]]),np.eye(2),sparse.eye(4,2,format='csr'),
                      np.array([0,0,1,1]),1,{'source_groups':['a','b','a','b']})
            self.assertEqual(context.exception.author_detail['native_coefficients'],[[-.2,.8]])


if __name__=='__main__':unittest.main()
