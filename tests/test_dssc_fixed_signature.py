import unittest
import numpy as np
from emfm.evaluation.dssc_major.fixed_signature import fixed_signature_nnls


class FixedSignatureTests(unittest.TestCase):
    def test_original_rna_recovery_after_marker_selection_and_signature_rescaling(self):
        phi=np.asarray([[.6,.1],[.2,.4],[.1,.2],[.1,.3]])
        truth=np.asarray([[.25,.75],[.8,.2]])
        y=(phi@truth.T).T*1e4
        selected=np.asarray([0,1]);retained=phi[selected].sum(0)
        signature=phi[selected]/retained
        np.testing.assert_allclose(fixed_signature_nnls(y,phi),truth,atol=1e-12)
        np.testing.assert_allclose(fixed_signature_nnls(y[:,selected],signature,retained),truth,atol=1e-12)
        np.testing.assert_allclose(fixed_signature_nnls(y[:,selected],signature*[7,.2],retained),truth,atol=1e-12)
        self.assertGreater(np.max(np.abs(fixed_signature_nnls(y[:,selected],signature)-truth)),.05)

    def test_invalid_axes_and_missing_mass_are_not_silent_zero_predictions(self):
        for y,ref,mass in [([[0,0]],[[1,0],[0,1]],None),([[1,2]],[[1,0],[0,0]],None),
                           ([[1,2]],[[1,0],[0,1]],[0,1]),([[1,2]],[[1,0],[0,1]],[1.1,1])]:
            with self.assertRaises(ValueError):fixed_signature_nnls(y,ref,mass)


if __name__=='__main__':unittest.main()
