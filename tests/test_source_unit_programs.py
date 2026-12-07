import contextlib
import io
import json
from math import comb
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from emfm.models.source_unit_programs import cluster_evidence_weights
from emfm.models.count_supported_programs import ConditionalPrograms,fit_programs
from emfm.evaluation.source_unit_programs import biological_evidence,native_evidence
from emfm.evaluation.count_supported_programs.native import run_native_count_programs
from emfm.evaluation.count_supported_programs.inputs import native_source_counts,native_source_halves
from emfm.evaluation.coherent_reference_cone.inputs import complete_group_profiles
from test_count_program_studies import tiny_case,plan
from test_affine_cone_studies import native_tiny


def unit_weights(x,ids=None,**kwargs):
    return cluster_evidence_weights([[sparse.csr_matrix(x)]],
           [[ids if ids is not None else ['cell'+str(i) for i in range(len(x))]]],unit_label='test independent units',**kwargs)


class SourceUnitProgramTests(unittest.TestCase):
    def test_finite_molecular_null_matches_exact_hypergeometric_enumeration(self):
        expected=0.;probability=0.;denominator=None
        # Fixed unequal RNA depths 1 and 4, exactly two molecules of gene 0.
        for a in (0,1):
            mass=comb(1,a)*comb(4,2-a)/comb(5,2);x=np.array([[a,1-a],[2-a,2+a]],float)
            _,audit=unit_weights(x);record=audit['types'][0]
            expected+=mass*record['observed_residual_square_sum'][0];probability+=mass
            denominator=record['molecular_null_expected_residual_square_sum'][0]
        self.assertAlmostEqual(probability,1.)
        self.assertAlmostEqual(expected,denominator,places=12)
        self.assertAlmostEqual(expected,2*3/4*(1-(1/5)**2-(4/5)**2),places=12)

    def test_unit_state_variation_downweights_and_more_independent_cells_add_evidence(self):
        flat,_=unit_weights(np.array([[5,5],[5,5]]))
        x=np.array([[10,0],[0,10]])
        variable,audit=unit_weights(x)
        np.testing.assert_array_equal(flat[0],np.ones(2));np.testing.assert_allclose(variable[0],1/19)
        more,_=unit_weights(np.tile(x,(2,1)))
        self.assertGreater(float(more[0][0]*40),float(variable[0][0]*20)*1.9)
        self.assertFalse(audit['physical_RNA_exposures_changed'])
        with self.assertRaises(ValueError):unit_weights(np.tile(x,(2,1)),ids=['a','b','a','b'])

    def test_availability_zero_RNA_and_fractional_policy(self):
        one,audit=unit_weights(np.array([[2,0,3]]));np.testing.assert_array_equal(one[0],1.)
        self.assertEqual(audit['types'][0]['unestimated_genes'],3)
        with_zero,_=unit_weights(np.array([[2,0],[0,0]]));np.testing.assert_array_equal(with_zero[0],1.)
        with self.assertRaises(ValueError):unit_weights(np.array([[.5,1.],[1.,.5]]))
        fractional,_=unit_weights(np.array([[.5,1.],[1.,.5]]),allow_fractional_counts=True)
        self.assertTrue(np.isfinite(fractional[0]).all())
        with self.assertRaises(ValueError):unit_weights(np.array([[1,-1],[2,3]]))

    def test_weighted_MAP_step_and_physical_depth_are_separate(self):
        x=np.array([[12.,3.],[2.,9.],[6.,5.],[4.,20.]])
        w=np.array([.2,1.,.5,.1]);m=ConditionalPrograms([x],2,evidence_weights=[w])
        np.testing.assert_array_equal(m.exposures[0],x.sum(axis=0));self.assertEqual(m.total,float(x.sum()))
        z=np.array([[.9,.1],[.2,.8],[.7,.3],[.1,.9]])
        profiles,_=m.m_step(z);mass=z.T@(x*w[:,None])+m.baselines[0][None,:]
        for j in range(2):
            answer=minimize(lambda p:-float(mass[j]@np.log(p)),[.5,.5],method='SLSQP',
                bounds=[(.00001,.99999)]*2,constraints={'type':'eq','fun':lambda p:p.sum()-1},options={'ftol':1e-12})
            self.assertTrue(answer.success);np.testing.assert_allclose(answer.x,profiles[0][j],atol=1e-7)
        fit=fit_programs(m,[('fixed',np.array([0,1,0,1]))])
        for t in fit['trials']:self.assertTrue(np.all(np.diff(t['objective_history'])<=1e-11))
        raw=ConditionalPrograms([x],2);ones=ConditionalPrograms([x],2,evidence_weights=[np.ones(4)])
        p,o=raw.m_step(z)
        np.testing.assert_array_equal(raw.evaluate(p,o)['responsibilities'],ones.evaluate(p,o)['responsibilities'])
        self.assertEqual(raw.evaluate(p,o)['objective_per_source_RNA'],ones.evaluate(p,o)['objective_per_source_RNA'])
        for bad in ([np.zeros(4)],[np.ones(3)],[np.ones(4)*2]):
            with self.assertRaises(ValueError):ConditionalPrograms([x],2,evidence_weights=bad)

    def test_zero_gene_collapse_preserves_objective_and_matched_initial_point(self):
        x=np.vstack([np.array([[90.,10.],[80.,20.],[10.,90.],[20.,80.]]),np.zeros((100,2))])
        starts=[('asymmetric_zero_labels',np.r_[np.array([0,0,1,1]),np.zeros(100,int)])]
        raw=ConditionalPrograms([x],2);collapsed=ConditionalPrograms([x],2,collapse_uninformative=True)
        a=fit_programs(raw,starts);b=fit_programs(collapsed,starts)
        self.assertTrue(a['converged']);self.assertTrue(b['converged'])
        self.assertEqual(a['trials'][0]['objective_history'][0],b['trials'][0]['objective_history'][0])
        self.assertAlmostEqual(a['objective_per_source_RNA'],b['objective_per_source_RNA'],places=10)
        self.assertLess(b['trials'][0]['iterations'],a['trials'][0]['iterations'])
        p,w=raw.m_step(b['responsibilities'])
        np.testing.assert_allclose(w,b['weights'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(p[0],b['profiles'][0],atol=1e-8,rtol=0)
        np.testing.assert_array_equal(a['labels'][:4],b['labels'][:4])
        nonzero=x[:4];c=fit_programs(ConditionalPrograms([nonzero],2),[('same',np.array([0,0,1,1]))])
        d=fit_programs(ConditionalPrograms([nonzero],2,collapse_uninformative=True),[('same',np.array([0,0,1,1]))])
        self.assertEqual(c['trials'][0]['objective_history'],d['trials'][0]['objective_history'])

    def test_biological_training_side_ignores_validation_cells_and_query_truth(self):
        case,_=tiny_case();p=plan();p['source_evidence_policy']='independent_unit_variance_v1'
        a,_=biological_evidence(case,p,side='A')
        # Reconstruct the frozen split and modify only B cells.
        import hashlib
        altered=[[m.copy().tolil() for m in group] for group in case['source_cells']]
        for d,group in enumerate(altered):
            for k,matrix in enumerate(group):
                key=str(p['seed'])+'|'+case['dataset']+'|'+case['case_id']+'|source'+str(d)+'|'+str(k)
                seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')
                order=np.random.default_rng(seed).permutation(matrix.shape[0]);index=order[len(order)//2:]
                matrix[index,:]=matrix[index,:]*5;group[k]=matrix.tocsr()
        b,_=biological_evidence({**case,'source_cells':altered,'truth':np.array([.9,.1]),'observed':case['observed']*20},p,side='A')
        for first,second in zip(a,b):np.testing.assert_array_equal(first,second)
        disabled,audit=biological_evidence(case,plan());self.assertIsNone(disabled);self.assertFalse(audit['enabled'])

    def test_native_source_availability_and_frozen_split_training_only(self):
        task,g,_,meta=native_tiny();p=plan();p['source_evidence_policy']='independent_unit_variance_v1'
        _,_,_,_,audit=complete_group_profiles(task,g,meta['pseudocount']);_,units=native_source_counts(task,audit)
        weights,evidence=native_evidence(task,units,p)
        self.assertTrue(all(t['estimated_genes']==0 for t in evidence['types']))
        for w in weights:np.testing.assert_array_equal(w,1.)
        bad=[list(group) for group in units];bad[0]=[np.array([4])]+bad[0][1:]
        with self.assertRaises(ValueError):native_evidence(task,bad,p)
        order=np.r_[np.repeat(np.arange(4),2),np.arange(4,8)]
        doubled={**task,'counts':task['counts'][order],'pure':task['pure'][order],
            'ids':np.array(['lib'+str(i) for i in range(12)]),'groups':task['groups'][order],
            'labels':task['labels'][order],'reference':np.arange(8),'calibration':np.array([8,9]),'evaluation':np.array([10,11])}
        _,_,_,_,audit=complete_group_profiles(doubled,g[order],meta['pseudocount']);_,units=native_source_counts(doubled,audit)
        _,split=native_source_halves(doubled,units,identity='libraries',seed=p['seed'])
        first,_=native_evidence(doubled,units,p,split_audit=split,side='A')
        changed=doubled['counts'].copy().tolil()
        b_ids={i for r in split['splits'] for i in r['library_ids']['B']}
        for i,name in enumerate(doubled['ids']):
            if name in b_ids:changed[i,:]=changed[i,:]*7
        second,_=native_evidence({**doubled,'counts':changed.tocsr()},units,p,split_audit=split,side='A')
        for a,b in zip(first,second):np.testing.assert_array_equal(a,b)

    def test_native_optional_policies_keep_all_original_roles_and_fold(self):
        task,g,_,meta=native_tiny();p=plan();p['native_datasets']['cellbench']={'folds':1,'original_pooled_RMSE':0.}
        p.update(source_evidence_policy='independent_unit_variance_v1',count_program_model={'collapse_uninformative':True})
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            result=run_native_count_programs([task],'cellbench',meta,p,folder,reference_groups={'tiny':g})
            self.assertTrue(result['pooled_baseline_replay_passed'])
            self.assertTrue(all(m['certified_folds']==1 for m in result['metrics']))
            audit=json.loads((Path(folder)/'program-audits.json').read_text())
            self.assertTrue(audit[0]['programs']['source_evidence']['enabled'])
            calibrations=json.loads((Path(folder)/'calibrations.json').read_text())
            self.assertTrue(all(r['calibration_ids']==['c0','c1'] for r in calibrations))


if __name__=='__main__':unittest.main()
