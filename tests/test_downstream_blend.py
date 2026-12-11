import unittest
import numpy as np
import os
import subprocess
import sys
from pathlib import Path
from emfm.evaluation.downstream_applications.blend import native_reference,extend_arrays


class DownstreamBlendTests(unittest.TestCase):
    def test_ragged_reference_removes_only_exact_padding(self):
        rng=np.random.default_rng(2);phi=rng.uniform(.1,1,(10,2,3));phi/=phi.sum(axis=0)
        phi[:,0,2]=phi[:,0,0]
        source,types,groups=native_reference(phi,[2,3])
        self.assertEqual(source.shape,(5,10));np.testing.assert_array_equal(types,[0,0,1,1,1])
        np.testing.assert_array_equal(source.toarray(),np.vstack([phi[:,0,:2].T,phi[:,1,:3].T]))
        self.assertEqual(len(set(groups)),5)
        wrong=phi.copy();wrong[:,0,2]=wrong[:,0,1]
        with self.assertRaises(ValueError):native_reference(wrong,[2,3])

    def test_original_predictions_are_preserved_and_not_overwritten(self):
        original={'sample_ids':np.asarray(['a','b']),'type_names':np.asarray(['B','T']),
            'GPGA':np.asarray([[.2,.8],[.7,.3]]),'GPGA__qualified':np.ones(2,dtype=bool)}
        added=np.asarray([[.3,.7],[.6,.4]])
        result=extend_arrays(original,{'blend-default-full-rna':(added,np.ones(2,dtype=bool))})
        for k,v in original.items():np.testing.assert_array_equal(result[k],v)
        result['GPGA'][0,0]=.99;self.assertEqual(original['GPGA'][0,0],.2)
        with self.assertRaises(ValueError):extend_arrays(original,{'GPGA':(added,np.ones(2,dtype=bool))})
        with self.assertRaises(ValueError):extend_arrays(original,{'blend-emmap-full-rna':(added[::-1,:1],np.ones(2,dtype=bool))})

    def test_unqualified_author_failure_remains_unqualified(self):
        original={'sample_ids':np.asarray(['a']),'type_names':np.asarray(['B','T']),
            'GPGA':np.asarray([[.2,.8]]),'GPGA__qualified':np.ones(1,dtype=bool)}
        result=extend_arrays(original,{'blend-emmap-full-rna':(np.full((1,2),np.nan),np.zeros(1,dtype=bool))})
        self.assertFalse(result['blend-emmap-full-rna__qualified'][0])
        self.assertTrue(np.isnan(result['blend-emmap-full-rna']).all())

    def test_real_author_entry_rejects_local_fitting_before_data_reads(self):
        script=Path(__file__).resolve().parents[1]/'scripts/downstream_applications/blend.py'
        env=dict(os.environ);env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,str(script)]
        for name in ['fit-directory','source-cache','archive-cache','rscript','storage-root','run-id','parent-manifest-sha256']:
            args+=['--'+name,'missing']
        args+=['--methods','blend-default-full-rna']
        r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('BLEND fitting requires Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)
        env.update(SLURM_JOB_ID='unit-test-sentinel',EMFM_JOB_SOURCE_COMMIT='unit-test-sentinel')
        r=subprocess.run(args+['blend-default-full-rna'],capture_output=True,text=True,encoding='utf-8',env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('setting must appear once',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)


if __name__=='__main__':unittest.main()
