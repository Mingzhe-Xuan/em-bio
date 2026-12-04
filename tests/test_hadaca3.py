from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np
from emfm.data.hadaca3 import audit_hadaca3


class Hadaca3Tests(unittest.TestCase):
    def fixture(self,directory):
        directory=Path(directory)
        def axis(h,key,values):h.create_dataset(key,data=np.asarray(values,dtype='S'))
        with h5py.File(directory/'ref.h5','w') as h:
            axis(h,'ref_bulkRNA/cell_types',['a','b']);axis(h,'ref_bulkRNA/genes',['g1','g2','g3'])
            axis(h,'ref_met/cell_types',['b','a']);axis(h,'ref_met/CpG_sites',['c1','c2'])
            h['ref_bulkRNA/data']=np.asarray([[.2,2,1],[3,.4,5]]);h['ref_met/data']=np.asarray([[.2,.4],[.3,.7]])
        for half in (1,2):
            ids=[f'{half}x',f'{half}y']
            with h5py.File(directory/f'mixes{half}_invitro_pdac.h5','w') as h:
                axis(h,'mix_rna/samples',ids);axis(h,'mix_rna/genes',['g3','g1','g2'])
                axis(h,'mix_met/samples',ids[::-1]);axis(h,'mix_met/CpG_sites',['c2','c1'])
                h['mix_rna/data']=np.asarray([[1,2,.7],[3,1,2]])*half
                h['mix_met/data']=np.asarray([[.5,.3],[.4,.6]])
            with h5py.File(directory/f'groundtruth{half}_invitro_pdac.h5','w') as h:
                axis(h,'groundtruth/samples',ids[::-1]);axis(h,'groundtruth/genes',['b','a'])
                h['groundtruth/data']=np.asarray([[.3,.7],[.6,.4]])
        return directory

    def test_pairing_reorders_explicitly_without_certifying_count_units(self):
        with tempfile.TemporaryDirectory() as directory:
            result=audit_hadaca3(self.fixture(directory));half=result['halves']['1']
            self.assertEqual(half['permutations']['dna_samples'],[1,0])
            self.assertEqual(half['permutations']['rna_genes'],[1,2,0])
            self.assertTrue(half['truth_on_simplex']);self.assertEqual(half['rna']['noninteger_fraction_observed'],1/6)
            self.assertFalse(result['raw_count_provenance_verified']);self.assertFalse(result['benchmark_frozen'])
            self.assertEqual(result['sample_ids_shared_between_halves'],[])

    def test_duplicate_missing_or_mismatched_axes_rejected(self):
        for key,new in (('mix_met/samples',['1x','1x']),('mix_met/samples',['1x','missing']),('mix_rna/genes',['g1','g2','wrong'])):
            with self.subTest(key=key,new=new),tempfile.TemporaryDirectory() as directory:
                path=self.fixture(directory)/'mixes1_invitro_pdac.h5'
                with h5py.File(path,'a') as h:del h[key];h[key]=np.asarray(new,dtype='S')
                with self.assertRaises(ValueError):audit_hadaca3(directory)

    def test_missing_values_and_half_overlap_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(directory)
            with h5py.File(Path(directory)/'mixes1_invitro_pdac.h5','a') as h:h['mix_met/data'][0,0]=np.nan
            with h5py.File(Path(directory)/'mixes2_invitro_pdac.h5','a') as h:h['mix_rna/data'][...]=np.asarray([[1,2,.7],[3,1,2]])
            result=audit_hadaca3(directory)
            self.assertEqual(result['halves']['1']['dna']['nonfinite'],1)
            self.assertIsNone(result['halves']['1']['dna']['row_total_min'])
            self.assertEqual(result['exact_rna_profiles_shared_between_halves'],2)
