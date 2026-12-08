import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.readouts import bayesprism_panel_audit,conditional_to_full_rna
from emfm.evaluation.external_baselines.advanced import infer
from emfm.evaluation.external_baselines.providers import Provider


class BayesPrismPanelTests(unittest.TestCase):
    def setUp(self):
        self.source=sparse.csr_matrix([[90.,10.],[1.,9.],[1.,3.],[2.,6.]])
        self.types=np.array([0,0,1,1]);self.query=np.array([[4.,6.],[9.,1.]])

    def test_retained_mass_matches_raw_pooled_author_collapse_not_mean_per_cell(self):
        retained,audit=bayesprism_panel_audit(self.source,self.types,2,['g1'],self.query)
        np.testing.assert_allclose(retained,[91/110,.25])
        self.assertNotAlmostEqual(retained[0],.5)
        self.assertEqual(audit['selected_gene_positions'],[0])
        np.testing.assert_allclose(audit['query_removed_RNA_fractions'],[.6,.1])
        truth=np.array([[.4,.6],[.2,.8]])
        conditional=truth*retained;conditional/=conditional.sum(1,keepdims=True)
        np.testing.assert_allclose(conditional_to_full_rna(conditional,retained),truth)
        self.assertFalse(audit['reference_update_guarantees_retained_mass_transfer'])

    def test_full_panel_identity_and_reordered_selected_gene_names(self):
        retained,audit=bayesprism_panel_audit(self.source,self.types,2,['g2','g1'],self.query)
        np.testing.assert_array_equal(retained,[1,1])
        np.testing.assert_array_equal(audit['query_removed_RNA_fractions'],[0,0])
        self.assertEqual(audit['selected_gene_positions'],[1,0])

    def test_invalid_native_axis_or_source_support_rejected(self):
        for names in [[],['g1','g1'],['g0'],['g3'],['g01'],['ENSG1']]:
            with self.assertRaises(ValueError):
                bayesprism_panel_audit(self.source,self.types,2,names,self.query)
        with self.assertRaises(ValueError):
            bayesprism_panel_audit(self.source,np.array([0,0,2,2]),2,['g1'],self.query)
        with self.assertRaises(ValueError):
            bayesprism_panel_audit(sparse.csr_matrix([[1,0],[0,2]]),np.array([0,1]),2,['g1'],[[1,2]])
        with self.assertRaises(ValueError):
            bayesprism_panel_audit(self.source,self.types,2,['g1'],[[1,2,3]])

    def test_optional_readout_preserves_native_defaults_inputs_and_coefficients(self):
        retained=np.array([91/110,.25]);truth=np.array([[.4,.6],[.2,.8]])
        native=truth*retained;native/=native.sum(1,keepdims=True)
        def fake_r(command,**kwargs):
            from subprocess import CompletedProcess
            folder=Path(command[5])
            self.assertIn(command[3],['bayesprism','bayesprism-full-rna'])
            self.assertFalse((folder/'groups.tsv').exists())
            from scipy.io import mmread
            np.testing.assert_array_equal(mmread(folder/'reference.mtx').toarray().T,self.source.toarray())
            np.savetxt(folder/'output.tsv',native,delimiter='\t')
            np.savetxt(folder/'native.tsv',native,delimiter='\t')
            np.savetxt(folder/'codes.tsv',[0,0]);(folder/'selected-genes.txt').write_text('g1\n')
            return CompletedProcess(command,0,'','')
        with patch('emfm.evaluation.external_baselines.advanced.subprocess.run',side_effect=fake_r):
            old,flags,old_detail=infer('bayesprism','author','Rscript',self.query,np.eye(2),self.source,self.types,31,{})
            full,flags,detail=infer('bayesprism-full-rna','author','Rscript',self.query,np.eye(2),self.source,self.types,31,{})
        np.testing.assert_allclose(old,native);np.testing.assert_allclose(full,truth)
        np.testing.assert_allclose(detail['native_coefficients'],native)
        self.assertTrue(flags.all());self.assertFalse(old_detail['full_original_panel_readout_applied'])
        self.assertTrue(detail['full_original_panel_readout_applied'])

    def test_provider_alias_uses_same_author_source_and_batch_scope(self):
        with patch('emfm.evaluation.external_baselines.providers.author_source',return_value=(Path('fixed'),{'revision':'same'})) as load:
            provider=Provider('bayesprism-full-rna','unused','unused','Rscript')
        self.assertEqual(load.call_args.args,('bayesprism','unused'))
        self.assertTrue(provider.batch_dependent)

    def test_optional_cli_guard_and_native_R_syntax(self):
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        args=[sys.executable,'scripts/external_baselines/run.py','--method','bayesprism-full-rna']
        for key in ['input','input-status','source-cache','archive-cache','rscript','storage-root',
                    'input-source','input-manifest-sha256','run-id','expected-source']:args+=['--'+key,'missing']
        r=subprocess.run(args,capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)
        rscript=shutil.which('Rscript')
        if rscript:
            result=subprocess.run([rscript,'--vanilla','-e','invisible(parse(file=commandArgs(TRUE)[1]))',
                                   'scripts/external_baselines/advanced_core.R'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
