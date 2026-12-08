from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from emfm.evaluation.response_evidence.study import response_statistics,matched_comparison,assemble_case,run,plot
from emfm.evaluation.program_evidence.statistics import permute_within_strata


def tiny_tables(root):
    types=['t'+str(k) for k in range(6)];donors=['d'+str(k) for k in range(8)]
    settings={'donors':donors,'types':types,'M':4,'condition':'ctrl','pseudocount':.5,
              'seed':31,'repeats':20,'expected_coherence_tests':192,'expected_interaction_tests':8}
    a=np.arange(1,49,dtype=float).reshape(8,6)+5;z=np.repeat(np.arange(4),2);w=np.arange(1,9)/36
    b=(a+.5)*np.repeat([2.,1.,3.,.7],2)[:,None]-.5
    r=response_statistics(a,b,z,w,pseudocount=.5)
    cases=[];tables={name:[] for name in ['heldout_gene_response','program_gene_mapping','heldout_response']}
    for donor in donors:
        identity={'dataset':'kang','case_id':donor+'|ctrl','donor':donor,'condition':'ctrl'}
        cases.append({**identity,'whole_query_donor_excluded':True,'paired_response_available':True})
        for g in range(8):
            tables['program_gene_mapping'].append({**identity,'panel_position':g,'gene_position':100+g,
                'program':int(z[g]),'mean_source_relative_RNA':w[g],'matched_null_stratum':g%2})
            for k,t in enumerate(types):
                tables['heldout_gene_response'].append({**identity,'gene_position':100+g,'type':t,'program':int(z[g]),
                    'raw_control_count':a[g,k],'raw_stimulated_count':b[g,k],'log2_relative_panel_response':r['gene_response'][g,k]})
        for m in range(4):
            for k,t in enumerate(types):
                tables['heldout_response'].append({**identity,'program':m,'type':t,'log2_relative_panel_response':r['program_response'][m,k]})
    (root/'case_evidence.json').write_text(json.dumps(cases))
    for name,rows in tables.items():
        with (root/(name+'.tsv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)
    return settings,cases,tables


class ResponseEvidenceTests(unittest.TestCase):
    def test_shared_amplitude_is_additive_after_type_normalization(self):
        a=np.array([[9.,1],[2,8],[3,7],[8,2]]);z=np.array([0,0,1,1]);w=np.ones(4)
        b=(a+.5)*np.array([3.,3.,.5,.5])[:,None]-.5
        r=response_statistics(a,b,z,w,pseudocount=.5)
        self.assertLess(r['interaction_RMS'],1e-14)
        np.testing.assert_allclose(r['coherence'],1.)
        type_specific=np.array([[3.,1.],[3.,1.],[1.,3.],[1.,3.]])
        broken=response_statistics(a,(a+.5)*type_specific-.5,z,w,pseudocount=.5)
        self.assertGreater(broken['interaction_RMS'],.1)
        relabelled=response_statistics(a,b,1-z,w,pseudocount=.5)
        np.testing.assert_allclose(relabelled['coherence'][::-1],r['coherence'])
        self.assertAlmostEqual(relabelled['interaction_RMS'],r['interaction_RMS'])

    def test_matched_permutations_preserve_source_stratum_and_program_sizes(self):
        z=np.array([0,0,1,1,0,0,1,1]);strata=np.repeat([0,1],4);rng=np.random.default_rng(71)
        for _ in range(20):
            p=permute_within_strata(z,strata,rng)
            for group in [0,1]:np.testing.assert_array_equal(np.bincount(p[strata==group]),np.bincount(z[strata==group]))
        a=np.arange(1,17).reshape(8,2);b=a[::-1]+1
        r=matched_comparison(a,b,z,np.ones(8),strata,pseudocount=.5,repeats=20,seed=17)
        again=matched_comparison(a,b,z,np.ones(8),strata,pseudocount=.5,repeats=20,seed=17)
        np.testing.assert_array_equal(r['null_coherence'],again['null_coherence'])
        self.assertEqual(r['null_coherence'].shape,(20,2,2));self.assertEqual(r['null_interaction'].shape,(20,))
        self.assertTrue(np.all(r['p_coherence']>=1/21));self.assertGreaterEqual(r['p_interaction'],1/21)

    def test_unmovable_null_and_no_source_support_remain_conservative(self):
        a=np.array([[4.,3.],[6.,7.],[3.,4.],[7.,6.]]);b=a[::-1]+2;z=np.array([0,0,1,1])
        r=matched_comparison(a,b,z,[1,1,0,0],np.arange(4),pseudocount=.5,repeats=10,seed=71)
        np.testing.assert_array_equal(r['p_coherence'],1.)
        self.assertEqual(r['p_interaction'],1.);self.assertFalse(r['coherence_eligible'][1])
        self.assertTrue(np.all(r['changed_gene_counts']==0))
        with self.assertRaises(ValueError):response_statistics(a,b,z,[-1,1,1,1],pseudocount=.5)

    def test_original_axis_response_replays_and_source_copies_cannot_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            settings,cases,tables=tiny_tables(Path(directory));case=cases[0]
            selected={name:[r for r in rows if r['donor']==case['donor']] for name,rows in tables.items()}
            def assemble(values,original=case):
                return assemble_case(values['heldout_gene_response'],values['program_gene_mapping'],values['heldout_response'],original,settings)
            result=assemble(selected);self.assertEqual(result[0].shape,(8,6))
            duplicate=deepcopy(selected);duplicate['program_gene_mapping']+=deepcopy(selected['program_gene_mapping'])
            np.testing.assert_array_equal(assemble(duplicate)[2],result[2])
            duplicate['program_gene_mapping'][-1]['matched_null_stratum']=99
            with self.assertRaisesRegex(ValueError,'copies'):assemble(duplicate)
            for table in ['heldout_gene_response','heldout_response']:
                missing=deepcopy(selected);missing[table].pop()
                with self.assertRaises(ValueError):assemble(missing)
            changed=deepcopy(selected);changed['heldout_gene_response'][0]['log2_relative_panel_response']+=1.
            with self.assertRaisesRegex(ValueError,'replay'):assemble(changed)
            with self.assertRaises(ValueError):assemble(selected,{**case,'whole_query_donor_excluded':False})

    def test_complete_eight_donor_two_hundred_family_and_scientific_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);parent=root/'parent';parent.mkdir();out=root/'out';out.mkdir()
            settings,_,_=tiny_tables(parent);before={p.name:p.read_bytes() for p in parent.iterdir()}
            summary=run(parent,settings,out)
            self.assertEqual(summary['tests'],200);self.assertEqual(summary['independent_biological_donors'],8)
            rows=json.loads((out/'comparisons.json').read_text());self.assertEqual(len(rows),200)
            self.assertTrue(all('q_matched_BH' in r for r in rows))
            self.assertEqual(summary['test_counts'],{'gene_sign_coherence':192,'shared_amplitude_interaction':8})
            plot(out);self.assertEqual(len(list(out.glob('*.pdf'))),2);self.assertEqual(len(list(out.glob('*.svg'))),2)
            self.assertEqual(before,{p.name:p.read_bytes() for p in parent.iterdir()})
            cases=json.loads((parent/'case_evidence.json').read_text());(parent/'case_evidence.json').write_text(json.dumps(cases[:-1]))
            with self.assertRaisesRegex(ValueError,'All eight'):run(parent,settings,out)

    def test_frozen_production_parent_counts_and_slurm_guard(self):
        s=json.loads(Path('configs/deconvolution-response-evidence-v1.json').read_text())
        self.assertEqual(s['parent']['job_id'],'3764');self.assertEqual(len(s['donors']),8)
        self.assertEqual(len(s['types'])*s['M']*len(s['donors']),s['expected_coherence_tests'])
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        r=subprocess.run([sys.executable,'scripts/response_evidence/run.py','--input','missing','--input-status','missing',
            '--storage-root','missing','--run-id','missing','--expected-source','missing'],capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('require Slurm',r.stderr)
        self.assertNotIn('FileNotFoundError',r.stderr)


if __name__=='__main__':unittest.main()
