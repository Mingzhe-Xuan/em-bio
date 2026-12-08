from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from emfm.evaluation.count_supported_programs.inputs import source_reference
from emfm.models.count_supported_programs import ConditionalPrograms
from emfm.models.program_profile import ProgramProfile
from emfm.evaluation.program_evidence.statistics import (
    source_log_response, heldout_response, unique_symbol_mapping, bh_adjust,
    expression_strata, permute_within_strata, enrichment, adjust_family)
from emfm.evaluation.program_evidence.annotations import frozen_annotations, read_gmt
from emfm.evaluation.program_evidence.study import aggregate_sources, describe_case, run_study


def tiny_case():
    records, rows = [], []
    for d in range(3):
        for condition in ('ctrl','stim'):
            for k in range(2):
                row = (np.arange(8)+1)*(d+k+1)
                if condition == 'stim':
                    row[:4] *= 2
                records.append({'donor':'d'+str(d),'condition':condition,'type':'t'+str(k)})
                rows.append(row)
    dataset = {'counts':sparse.csr_matrix(np.asarray(rows)), 'metadata':pd.DataFrame(records),
               'fields':{'donor':'donor','condition':'condition','type':'type'},
               'donors':['d0','d1','d2'],'pseudocount':.5,'symbols':list('ABCDEFGH')}
    case = {'dataset':'kang','case_id':'d0|ctrl','donor':'d0','condition':'ctrl',
            'types':['t0','t1'],'genes':list(range(8))}
    source,query,_ = aggregate_sources(dataset['counts'],dataset['metadata'],dataset['fields'],case,['d1','d2'])
    ref,_ = source_reference(source,[.5,.5])
    labels = np.repeat([0,1],4)
    model = ConditionalPrograms(source,groups=2)
    profiles,weights = model.m_step(np.eye(2)[labels])
    arrays = {'case0_reference':ref,'case0_count':labels,'case0_gene_responsibilities':np.eye(2)[labels],
              'case0_program_weights':weights,**{'case0_source_program_type'+str(k):p for k,p in enumerate(profiles)}}
    audit = {'converged':True,'exposures':[e.tolist() for e in model.exposures]}
    prepared = ProgramProfile(query.sum(axis=1),ref,labels)
    pre = np.ones(prepared.components)/prepared.components
    result = prepared.evaluate(pre)
    fit = {'converged':True,'pre_response_component_weights':pre,
           'group_amplitudes':result['group_amplitudes'],'weights':result['type_RNA_weights']}
    settings = {'expected_cases':{'kang':1},'program_groups':2,'strata_bins':2,'seed':7,
                'term_minimum':2,'term_maximum':6,'null_repeats':19,
                'paired_conditions':['ctrl','stim'],'heldout_pseudocount':.5}
    databases = {'tiny':{'first':set('ABCD'),'second':set('EFGH')}}
    return case,arrays,audit,fit,dataset,settings,databases


class EvidenceStatisticsTests(unittest.TestCase):
    def test_source_exposure_baseline_is_zero_and_axes_checked(self):
        np.testing.assert_allclose(source_log_response([[.25,.75],[.25,.75]],[1,3]),0)
        with self.assertRaises(ValueError):source_log_response([[.5,.5]],[0,3])
        with self.assertRaises(ValueError):source_log_response([[.5,.4]],[1,3])

    def test_heldout_relative_response_has_no_absolute_rna_claim(self):
        x=np.array([[1,2],[3,4],[5,6],[7,8]])
        np.testing.assert_allclose(heldout_response(x,x,[0,0,1,1],pseudocount=.5),0)
        y=x.copy();y[:2]*=4
        h=heldout_response(x,y,[0,0,1,1],pseudocount=.5)
        self.assertTrue(np.all(h[0]>0));self.assertTrue(np.all(h[1]<0))
        with self.assertRaises(ValueError):heldout_response(x,y,[0,0,2,2],pseudocount=.5)

    def test_mapping_excludes_ambiguity_even_outside_selected_panel(self):
        rows=unique_symbol_mapping(['A','B','B','C','D',''],np.array([0,1,3,4,5]),
                                   np.array([True,True,False,True,True]),set('ABC'))
        self.assertEqual([r['reason'] for r in rows],['included','ambiguous_symbol',
                         'no_observed_source_support','not_annotated','missing_symbol'])
        with self.assertRaises(ValueError):unique_symbol_mapping(['A'],np.array([0,0]),np.ones(2,bool),{'A'})

    def test_bh_includes_zero_hit_tests_and_joint_database_family(self):
        rows=[{'p_ORA':.01,'p_expression_matched':.01,'database':'a'},
              {'p_ORA':.04,'p_expression_matched':.04,'database':'b'},
              {'p_ORA':1.,'p_expression_matched':1.,'database':'a'}]
        adjust_family(rows)
        np.testing.assert_allclose([r['q_ORA'] for r in rows],[.03,.06,1])
        np.testing.assert_allclose(bh_adjust([1,0,0]),[1,0,0])

    def test_matched_null_keeps_sizes_in_every_stratum_and_ties_together(self):
        z=np.array([0,0,1,1,0,1]);s=np.array([0,0,0,0,1,1])
        rng=np.random.default_rng(4)
        for _ in range(20):
            p=permute_within_strata(z,s,rng)
            for group in [0,1]:
                np.testing.assert_array_equal(np.bincount(p[s==group]),np.bincount(z[s==group]))
        strata=expression_strata(np.ones(6),np.ones(6),bins=4)
        self.assertEqual(len(set(strata)),1)

    def test_overrepresentation_matches_known_hypergeometric_not_genome_background(self):
        z=np.repeat([0,1],4)
        mapping=unique_symbol_mapping(list('ABCDEFGH'),np.arange(8),np.ones(8,bool),set('ABCDEFGH'))
        sets={'first':set('ABCD'),'zero':{'Z'},'all':set('ABCDEFGH')}
        rows,audit=enrichment(z,mapping,sets,np.zeros(8,int),database='tiny',minimum=2,maximum=6,repeats=19,seed=8)
        self.assertEqual(len(rows),2);self.assertEqual(audit['background_genes'],8)
        self.assertAlmostEqual(rows[0]['p_ORA'],1/70)
        self.assertEqual(rows[0]['enrichment_fold'],2)
        self.assertEqual(rows[1]['p_ORA'],1)
        self.assertEqual(rows[1]['hits'],0)
        self.assertEqual(len(audit['untested_terms']),2)
        json.dumps(audit)

    def test_degenerate_null_and_unannotated_background_are_retained(self):
        mapping=unique_symbol_mapping(list('ABCD'),np.arange(4),np.ones(4,bool),set('ABCD'))
        rows,audit=enrichment([0,0,1,1],mapping,{'first':{'A','B'}},[0,0,1,1],
                              database='tiny',minimum=1,maximum=4,repeats=9,seed=1)
        self.assertEqual(audit['movable_strata'],0)
        self.assertTrue(all(r['p_expression_matched']==1 for r in rows))
        bad=deepcopy(mapping);bad[1]['symbol']='A'
        with self.assertRaises(ValueError):enrichment([0,0,1,1],bad,{},[0,0,1,1],database='x',minimum=1,maximum=4,repeats=9,seed=1)


class EvidenceIOTests(unittest.TestCase):
    def test_frozen_annotation_sha_and_duplicate_terms(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'tiny.gmt';p.write_text('first\turl\tA\tB\n')
            self.assertEqual(read_gmt(p),{'first':{'A','B'}})
            manifest={'species':'Homo sapiens','databases':[{'name':'tiny','format':'gmt_symbol',
                'version':'artificial-test-v1','downloaded_at':'2000-01-01','url':'https://example.org/tiny',
                'file':p.name,'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]}
            m=root/'manifest.json';m.write_text(json.dumps(manifest));sha=hashlib.sha256(m.read_bytes()).hexdigest()
            result,audit=frozen_annotations(m,sha,root)
            self.assertEqual(result,{'tiny':{'first':{'A','B'}}});self.assertEqual(audit[0]['terms'],1)
            p.write_text('first\turl\tA\tB\nfirst\turl\tC\n')
            with self.assertRaises(ValueError):read_gmt(p)
            with self.assertRaises(ValueError):frozen_annotations(m,sha,root)

    def test_whole_query_donor_exclusion_and_original_source_axes(self):
        c,audit_arrays,audit,fit,dataset,settings,db=tiny_case()
        result=describe_case(c,audit_arrays,'case0',audit,fit,dataset,settings,db)
        self.assertEqual(len(result['source_response']),8)
        self.assertEqual(len(result['heldout_response']),4)
        self.assertEqual(len(result['heldout_gene_response']),16)
        self.assertTrue(result['whole_query_donor_excluded'])
        with self.assertRaises(ValueError):aggregate_sources(dataset['counts'],dataset['metadata'],dataset['fields'],c,['d0','d1'])
        broken=deepcopy(audit_arrays);broken['case0_reference']=broken['case0_reference'][::-1]
        with self.assertRaisesRegex(ValueError,'reference/source order'):describe_case(c,broken,'case0',audit,fit,dataset,settings,db)

    def test_query_amplitudes_must_replay_and_baron_has_no_invented_treatment(self):
        c,a,au,f,d,s,db=tiny_case()
        bad=deepcopy(f);bad['group_amplitudes']=np.array([99,99])
        with self.assertRaisesRegex(ValueError,'readout replay'):describe_case(c,a,'case0',au,bad,d,s,db)
        c['dataset']='baron'
        result=describe_case(c,a,'case0',au,f,d,s,db)
        self.assertEqual(result['heldout_response'],[])
        self.assertFalse(result['paired_response_available'])

    def test_artificial_integration_and_failed_case_denominator(self):
        c,a,au,f,d,s,db=tiny_case()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);parent=root/'parent';parent.mkdir()
            identity={k:c[k] for k in ['dataset','case_id','donor','condition','types']}
            (parent/'cases.json').write_text(json.dumps([c]))
            (parent/'program-audits.json').write_text(json.dumps([{**identity,'programs':{'count':au}}]))
            encode=lambda x:x.tolist() if hasattr(x,'tolist') else x
            with gzip.open(parent/'fit-traces.jsonl.gz','wt') as stream:
                stream.write(json.dumps({**identity,'method':'shared_count4','fit':f},default=encode)+'\n')
            np.savez_compressed(parent/'program-references.npz',**a)
            out=root/'out';out.mkdir()
            result=run_study(parent,{'kang':d},db,s,out)
            self.assertEqual(result['original_cases'],1);self.assertEqual(result['qualified_descriptions'],1)
            self.assertFalse(result['pathway_activation_or_causality_claim'])
            au['exposures'][0][0]+=1
            (parent/'program-audits.json').write_text(json.dumps([{**identity,'programs':{'count':au}}]))
            failed=root/'failed';failed.mkdir()
            result=run_study(parent,{'kang':d},db,s,failed)
            self.assertEqual(result['original_cases'],1);self.assertEqual(result['failed_descriptions'],1)
            self.assertEqual(result['qualified_descriptions'],0)
            self.assertEqual(len(json.loads((failed/'failure_summary.json').read_text())),1)

    def test_real_cli_requires_slurm_before_reading_biology(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,'scripts/program_evidence/run.py','--layout','absent','--layout-sha256','x',
                 '--annotation-manifest','absent','--annotation-sha256','x','--annotation-root','absent',
                 '--storage-root','absent','--expected-source','x','--run-id','tiny']
        r=subprocess.run(command,env=env,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0);self.assertIn('require Slurm',r.stderr)

    def test_artificial_scientific_figures_keep_fold_identity_and_tables(self):
        from emfm.evaluation.program_evidence.figures import plot
        from emfm.evaluation.paired_analysis.study import write_rows
        c,a,au,f,d,s,db=tiny_case()
        db={'tiny':{str(i)+' / '+'A very long biological pathway label with additional mechanistic details '*3:
                    set('ABCD') for i in range(12)}}
        result=describe_case(c,a,'case0',au,f,d,s,db)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            identity={k:c[k] for k in ['dataset','case_id','donor','condition']}
            (root/'case_evidence.json').write_text(json.dumps([{**identity,'program_sizes':result['program_sizes']}]))
            for name in ['source_response','query_amplitudes','heldout_response','enrichment_all']:
                write_rows(root/(name+'.tsv'),[{**identity,**r} for r in result[name]])
            before={p.name:p.read_bytes() for p in root.glob('*.tsv')}
            with warnings.catch_warnings():
                warnings.filterwarnings('error',message='.*[Ll]ayout.*',category=UserWarning)
                paths=plot(root)
            self.assertEqual(len(paths),8)
            for name in paths:
                data=(root/name).read_bytes()
                self.assertTrue(data.startswith(b'%PDF') if name.endswith('.pdf') else b'<svg' in data)
            self.assertEqual(before,{p.name:p.read_bytes() for p in root.glob('*.tsv')})

    def test_summary_does_not_create_cross_fold_inference(self):
        from emfm.evaluation.program_evidence.summary import summarize
        from emfm.evaluation.paired_analysis.study import write_rows
        c,a,au,f,d,s,db=tiny_case();result=describe_case(c,a,'case0',au,f,d,s,db)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'report';out.mkdir()
            identity={k:c[k] for k in ['dataset','case_id','donor','condition']}
            (root/'case_evidence.json').write_text(json.dumps([{**identity,'program_sizes':result['program_sizes']}]))
            for name in ['program_gene_mapping','heldout_response','enrichment_all']:
                write_rows(root/(name+'.tsv'),[{**identity,**r} for r in result[name]])
            before=(root/'enrichment_all.tsv').read_bytes()
            report=summarize(root,out)
            self.assertEqual(report['qualified_cases'],1);self.assertEqual(report['heldout_paired_donors'],1)
            self.assertEqual(report['total_program_term_tests'],4)
            self.assertFalse(report['new_pvalues_or_model_refits']);self.assertFalse(report['across_fold_FDR_control_claim'])
            self.assertEqual(before,(root/'enrichment_all.tsv').read_bytes())

    def test_replot_cli_requires_slurm(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,'scripts/program_evidence/replot.py','--parent','absent','--status','absent',
                 '--parent-source','x','--parent-manifest-sha256','x','--storage-root','absent',
                 '--run-id','x','--expected-source','x']
        r=subprocess.run(command,env=env,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0);self.assertIn('require Slurm',r.stderr)


if __name__ == '__main__':
    unittest.main()
