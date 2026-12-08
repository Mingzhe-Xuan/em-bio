import os,subprocess,sys,unittest
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.frozen import merged_gene_axis,native_state_row_formats


class ExternalFrozenTest(unittest.TestCase):
    def test_exact_duplicate_ids_merge_without_loss_or_guessed_symbols(self):
        x=sparse.csr_matrix([[2,3,5],[7,11,13]])
        a,genes=merged_gene_axis(x,['ENSG1','ENSG1','UNKNOWN'])
        np.testing.assert_array_equal(genes,['ENSG1','UNKNOWN'])
        np.testing.assert_array_equal(a.toarray(),[[5,5],[18,13]])
        with self.assertRaises(ValueError):merged_gene_axis(x,['ENSG1'])

    def test_native_deep_pool_formats_preserve_unambiguous_model_contract(self):
        x=sparse.csr_matrix([[100,200],[6_000_000,2]])
        a,formats=native_state_row_formats(x)
        self.assertEqual(formats,['log1p','raw'])
        np.testing.assert_allclose(a.toarray()[0],np.log1p([100,200]),atol=1e-6)
        np.testing.assert_array_equal(a.toarray()[1],[6_000_000,2])

    def test_snapshot_and_316m_guards_precede_any_resource_read(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        for script,args in [('snapshot.py',['--source','a'*40,'--environment','missing','scripts/missing.py']),
                            ('download_316m.py',['--storage-root','missing','--expected-source','missing','--run-id','missing']),
                            ('diagnose_runtime.py',['--kind','cuda','--expected-source','missing','--run-id','missing'])]:
            r=subprocess.run([sys.executable,'scripts/external_baselines/'+script,*args],capture_output=True,text=True,env=env)
            self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr)
            self.assertNotIn('FileNotFoundError',r.stderr)

    def test_resource_range_recovery_guard_before_inventory_read(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        args=[sys.executable,'scripts/external_baselines/recover_payloads.py']
        for key in ['inventory','resource-root','storage-root','inventory-sha256','expected-source','run-id']:args+=['--'+key,'missing']
        for extra in ([], ['--native-proxy-chain']):
            r=subprocess.run(args+extra,capture_output=True,text=True,env=env)
            self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)
