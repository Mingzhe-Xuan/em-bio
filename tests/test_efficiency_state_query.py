import unittest
import numpy as np
from emfm.evaluation.efficiency.state_query import check_context


class StateQueryContextTests(unittest.TestCase):
    def fixture(self):
        cold={'token_ids':np.arange(24,dtype=np.int32).reshape(6,4),'weights':np.arange(24,dtype=np.float32).reshape(6,4)/100,
            'masks':np.zeros((6,4),bool)}
        indices=np.array([4,5]);live={k:v[indices].copy() for k,v in cold.items()}
        return indices,np.array([5]),live,cold

    def test_original_query_position_inside_unchanged_batch_is_retained(self):
        np.testing.assert_array_equal(check_context(*self.fixture()),[1])

    def test_changed_tie_order_weights_or_mask_cannot_be_accepted(self):
        for name in ['token_ids','weights','masks']:
            indices,query,live,cold=self.fixture()
            if name=='masks':live[name][0,0]=True
            else:live[name][0,0]+=1
            with self.assertRaises(AssertionError):check_context(indices,query,live,cold)

    def test_missing_query_duplicate_batch_or_wrong_original_rows_rejected(self):
        for indices,query in [(np.array([4,4]),np.array([4])),(np.array([4,5]),np.array([3])),(np.array([4,5]),np.array([5,5])),
                (np.array([4.,5.]),np.array([5])),(np.array([-2,-1]),np.array([-1]))]:
            _,_,live,cold=self.fixture()
            with self.assertRaises(ValueError):check_context(indices,query,live,cold)
        indices,query,live,cold=self.fixture()
        with self.assertRaises(AssertionError):check_context(indices-1,np.array([4]),live,cold)


if __name__=='__main__':unittest.main()
