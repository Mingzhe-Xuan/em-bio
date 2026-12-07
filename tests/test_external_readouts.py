import unittest
import os,subprocess,sys
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.readouts import source_retained_rna,conditional_to_full_rna,reference_mixture_to_full_rna


class ExternalReadoutTest(unittest.TestCase):
    def test_multireference_panel_conditioning_is_inverted_using_native_weights(self):
        # Full reference RNA masses: type0=.6 split .1/.5, type1=.4.
        # Retained shares .9/.2/.5 give visible masses .09/.10/.20.
        q=np.array([[.19/.39,.20/.39]])
        weights=[np.array([[.09/.19,.10/.19]]),np.ones((1,1))]
        retained=[np.array([.9,.2]),np.array([.5])]
        np.testing.assert_allclose(reference_mixture_to_full_rna(q,weights,retained),[[.6,.4]],atol=1e-12)
        np.testing.assert_allclose(reference_mixture_to_full_rna([[0,1]],[np.zeros((1,2)),np.ones((1,1))],retained),[[0,1]])
        with self.assertRaises(ValueError):reference_mixture_to_full_rna(q,weights,[[0,.2],[.5]])
    def test_real_source_audit_guard_precedes_data_reads(self):
        args=[sys.executable,'scripts/external_baselines/audit_blade_inputs.py']
        for key in ['input','input-status','storage-root','input-source','input-manifest-sha256','expected-source','run-id']:args+=['--'+key,'missing']
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        r=subprocess.run(args,capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)
    def test_selected_panel_fraction_is_not_silently_full_rna(self):
        source=sparse.csr_matrix([[9,1],[18,2],[1,3],[2,6]])
        retained=source_retained_rna(source,[0,0,1,1],2,[True,False])
        np.testing.assert_allclose(retained,[.9,.25])
        truth=np.array([[.4,.6]]);conditional=truth*retained;conditional/=conditional.sum(axis=1,keepdims=True)
        np.testing.assert_allclose(conditional_to_full_rna(conditional,retained),truth,atol=1e-12)
        np.testing.assert_allclose(source_retained_rna(source,[0,0,1,1],2,[True,True]),[1,1])
        with self.assertRaises(ValueError):conditional_to_full_rna(conditional,[0,.25])
        with self.assertRaises(ValueError):source_retained_rna(source,[0,0,1,1],2,[False,False])
