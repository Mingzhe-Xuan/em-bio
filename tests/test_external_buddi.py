import unittest
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.buddi import source_pseudomixtures


class BuddiSourceMixturesTest(unittest.TestCase):
    def test_exact_rna_additivity_and_deterministic_source_labels(self):
        x=sparse.csr_matrix([[10,0],[0,50],[20,0],[0,100]])
        args=(x,np.array([0,1,0,1]),['a','a','b','b'],2,12,123,True)
        profiles,labels,groups,names=source_pseudomixtures(*args)
        np.testing.assert_allclose(profiles,labels,atol=1e-15)
        np.testing.assert_allclose(profiles.sum(axis=1),1)
        np.testing.assert_array_equal(source_pseudomixtures(*args)[0],profiles)
        self.assertEqual(names,['a','b']);self.assertTrue(np.all(groups<len(names)))

    def test_technical_unpaired_libraries_are_not_fake_donors(self):
        x=sparse.csr_matrix([[10,0],[0,50],[20,0],[0,100]])
        args=(x,np.array([0,1,0,1]),['a','b','c','d'],2,12,123)
        _,_,_,names=source_pseudomixtures(*args,False)
        self.assertEqual(names,['technical-source'])
        with self.assertRaisesRegex(ValueError,'paired source donors'):source_pseudomixtures(*args,True)
