from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from emfm.models.lineage_consistency import ConsistencySettings,clone_contributions,diagnose_common_operator
from emfm.models.lineage_moment_diagnostics import MomentDiagnosticSettings,diagnose_moment_contributions
from emfm.models.lineage_moment_diagnostics import bootstrap


class MomentDiagnosticTests(unittest.TestCase):
    def fixture(self):
        X=np.array([[2,0],[0,2],[3,1],[1,3],[2,2],[4,0],[0,4],[1,1]])
        Y=np.array([[1,1],[1,2],[2,1],[1,2],[2,3],[2,1],[1,2],[1,1]])
        return X,Y

    def settings(self):return MomentDiagnosticSettings(bootstrap_replicates=9,minimum_active_clones=4)

    def contributions(self):
        X,Y=self.fixture();G,H,info=clone_contributions(X,Y)
        return G,H,info

    def test_exact_original_smooth_kernel_equivalence_all_draws(self):
        X,Y=self.fixture();G,H,info=self.contributions();settings=self.settings()
        new=diagnose_moment_contributions(G,H,sampling_declaration_supported=info['sampling_declaration_supported'],settings=settings)
        old=diagnose_common_operator(X,Y,settings=ConsistencySettings(bootstrap_replicates=9,minimum_active_clones=4))
        for key in ('status','statistic','p_value','bootstrap_statistics','reject_common_operator_at_alpha','shared_fit'):
            self.assertEqual(new[key],old[key])
        self.assertEqual(new['bootstrap_reference_tail_fraction'],old['p_value'])

    def test_negative_declaration_withholds_p_but_retains_reference(self):
        G,H,_=self.contributions()
        good=diagnose_moment_contributions(G,H,sampling_declaration_supported=True,settings=self.settings())
        bad=diagnose_moment_contributions(G,H,sampling_declaration_supported=False,settings=self.settings())
        self.assertEqual(bad['status'],'control_without_sampling_guarantee');self.assertIsNone(bad['p_value'])
        self.assertIsNone(bad['reject_common_operator_at_alpha'])
        self.assertEqual(bad['bootstrap_reference_tail_fraction'],good['p_value'])
        self.assertEqual(bad['bootstrap_statistics'],good['bootstrap_statistics'])

    def test_failed_bootstrap_draw_retains_full_denominator_and_refuses_inference(self):
        G,H,_=self.contributions();original=bootstrap.fit_shared_operator;calls=0
        def project(*args,**kwargs):
            nonlocal calls
            calls+=1
            if calls==2:return {'status':'rank_deficient'}
            return original(*args,**kwargs)
        with patch.object(bootstrap,'fit_shared_operator',side_effect=project):
            result=diagnose_moment_contributions(G,H,sampling_declaration_supported=True,settings=self.settings())
        self.assertEqual(result['status'],'bootstrap_rank_or_condition_failure')
        self.assertEqual(result['bootstrap_failures'],1);self.assertEqual(len(result['bootstrap_statistics']),9)
        self.assertIsNone(result['bootstrap_statistics'][0]);self.assertIsNone(result['p_value'])
        self.assertIsNone(result['bootstrap_reference_tail_fraction'])

    def test_shape_finiteness_rank_sample_and_settings_guards(self):
        G,H,_=self.contributions()
        for first,last in ((G[:,:,:,0],H),(G,np.full_like(H,np.nan))):
            with self.assertRaises(ValueError):diagnose_moment_contributions(first,last,sampling_declaration_supported=True)
        result=diagnose_moment_contributions(G,H,sampling_declaration_supported=True)
        self.assertEqual(result['status'],'insufficient_active_clones')
        result=diagnose_moment_contributions(np.zeros_like(G),np.ones_like(H),sampling_declaration_supported=True,settings=self.settings())
        self.assertEqual(result['status'],'rank_deficient');self.assertIsNone(result['p_value'])
        with self.assertRaises(ValueError):replace(self.settings(),bootstrap_replicates=True).validate()
