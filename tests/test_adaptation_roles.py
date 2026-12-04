import unittest
import numpy as np
from emfm.data.adaptation_roles import independent_adaptation_roles
from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
from test_independent_truth import synthetic_table


class AdaptationRoleTests(unittest.TestCase):
    def test_final_budget_exact_group_holdout_and_query_identity_invariance(self):
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()))
        for mixture,fold in axes['folds'].items():
            roles=independent_adaptation_roles(fold,axes['pure_components'],axes['groups'],samples)
            self.assertEqual(len(roles['inner_training']),24);self.assertEqual(len(roles['inner_validation']),9);self.assertEqual(len(roles['final_training']),33)
            self.assertFalse(set(roles['evaluation'])&set(roles['final_training']))
            reserved=roles['reserved_inner_composition'];self.assertNotEqual(reserved,mixture)
            self.assertTrue(set(np.flatnonzero(axes['groups']==reserved))<=set(roles['inner_validation']))
            for k in range(6):
                self.assertEqual(np.sum(axes['pure_components'][roles['inner_training']]==k),2)
                self.assertEqual(np.sum(axes['pure_components'][roles['inner_validation']]==k),1)
            changed=np.asarray(samples,dtype=object);changed[fold['evaluation']]=['outer'+str(i) for i in range(3)]
            again=independent_adaptation_roles(fold,axes['pure_components'],axes['groups'],changed)
            np.testing.assert_array_equal(roles['inner_training'],again['inner_training'])
