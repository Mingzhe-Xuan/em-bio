import unittest
import numpy as np
from emfm.data.native_tokens import native_token_features,verify_native_replay


class TokenFeatureTests(unittest.TestCase):
    def test_gene_repetition_zero_weight_presence_and_separate_cls(self):
        ids=np.asarray([[1,5,5,6],[0,2,3,4]]);weights=np.asarray([[9,2,2,0],[8,1,0,3]])
        values=native_token_features(ids,weights,8).toarray()
        self.assertEqual(values.shape,(2,17));self.assertEqual(values[0,5],4)
        self.assertEqual(values[0,8+5],2);self.assertEqual(values[0,8+6],1)
        self.assertEqual(values[0,6],0);self.assertEqual(values[0,-1],9)
        self.assertEqual(values[0,1],0)
        perm=np.asarray([0,3,1,2])
        np.testing.assert_array_equal(native_token_features(ids[:,perm],weights[:,perm],8).toarray(),values)
        for bad_ids,bad_w in ((ids.astype(float),weights),(ids,weights[:,:-1]),(ids,weights*np.nan),(ids+8,weights)):
            with self.assertRaises(ValueError):native_token_features(bad_ids,bad_w,8)
        bad=weights.copy();bad[0,2]=3
        with self.assertRaises(ValueError):native_token_features(ids,bad,8)

    def test_replay_dimensions_ids_finiteness_and_declared_tolerance(self):
        a={'cell_ids':np.asarray(['a']),'pooled_ids':np.asarray(['p']),'embeddings':np.zeros((1,2)),'pooled_embeddings':np.zeros((1,2))}
        b={**a,'embeddings':np.full((1,2),1e-5)}
        self.assertEqual(verify_native_replay(a,b)['maximum_absolute_embedding_difference'],1e-5)
        for changed in ({'embeddings':np.full((1,2),.01)},{'embeddings':np.full((1,2),np.nan)},{'pooled_embeddings':np.zeros((2,2))}):
            with self.assertRaises(ValueError):verify_native_replay(a,{**a,**changed})
