import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from emfm.evaluation.program_budget.native import run_native_budget
from emfm.evaluation.program_budget.study import run_budget_study
from emfm.models.programwise_rna import ProgramwiseRNA, fit_programwise
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free
from test_affine_cone_studies import native_tiny
from test_affine_reference_cone import example


def plan():
    p = json.loads(Path('configs/deconvolution-program-budget-v1.json').read_text())
    p['program_groups'] = 1
    return p


class ProgramBudgetStudyTests(unittest.TestCase):
    def test_native_roles_calibrations_and_failed_denominators(self):
        task, g, _, meta = native_tiny(); p = plan()
        for dataset in ('cellbench', 'gse220605'):
            p['native_datasets'][dataset] = {'folds': 1, 'original_pooled_RMSE': 0.}
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
                result = run_native_budget([task], dataset, meta, p, folder, reference_groups={'tiny': g})
                self.assertTrue(result['pooled_baseline_replay_passed'])
                self.assertTrue(all(r['certified_folds'] == 1 for r in result['metrics']))
                cal = json.loads((Path(folder)/'calibrations.json').read_text())
                self.assertTrue(all(r['calibration_ids'] == ['c0', 'c1'] for r in cal))
        with tempfile.TemporaryDirectory() as folder, patch('emfm.evaluation.program_budget.native.fit_program_case', return_value={'converged':False,'status':'injected_failure'}), contextlib.redirect_stdout(io.StringIO()):
            result = run_native_budget([task], 'cellbench', meta, p, folder, reference_groups={'tiny':g})
            self.assertTrue(all(r['RMSE_all_folds'] is None for r in result['metrics'] if r['method'].startswith('budget_')))
            self.assertEqual(result['fit_attempts']['budget_type_e0'], 4)

    def test_truth_invariance_witness_and_nested_likelihood(self):
        y, r = example(); p = plan()
        raw = fit_strict_free(TemplateGeneContext(y, r, np.empty((4, 0))))
        old = fit_programwise(ProgramwiseRNA(y, r, np.zeros(4, int)))
        profiles = {('tiny','case',m): {'fit':raw,'attempt_wall_seconds':1.} for m in p['profile_controls']}
        coherent = {('tiny','case',m): {'fit':raw,'attempt_wall_seconds':1.} for m in p['coherent_controls']}
        programs = {('tiny','case',m): {'fit':old,'attempt_wall_seconds':1.} for m in p['program_controls']}
        p.update(expected_pools=1, datasets={'tiny':{'expected_pools':1,'expected_donors':1}})
        p['new_methods'] = ['budget_type_e0','budget_type_unbounded']; p['methods'] = p['controls']+p['new_methods']
        case = dict(dataset='tiny',case_id='case',donor='d',condition='c',types=['a','b'],reference=r,observed=y,genes=np.arange(4),parent_free_fit=raw)
        predictions = []
        for truth in (np.array([.5,.5]), np.array([.1,.9])):
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
                summary = run_budget_study([{**case, 'truth':truth}], p, folder, parent_profile_fits=profiles, parent_coherent_fits=coherent, parent_program_fits=programs)
                self.assertTrue(summary['all_nested_likelihood_checks'])
                self.assertTrue(summary['all_original_control_replays'])
                self.assertEqual(summary['new_fit_calls'], 2)
                rows = [json.loads(s) for s in (Path(folder)/'predictions.jsonl').read_text().splitlines()]
                predictions.append(next(r['prediction'] for r in rows if r['method']=='budget_type_e0'))
                with gzip.open(Path(folder)/'frozen-witnesses.jsonl.gz','rt') as stream:
                    witness = json.loads(stream.readline())
                self.assertEqual(witness['witness']['new_fits'], 0)
        np.testing.assert_array_equal(*predictions)

    def test_cli_requires_slurm_before_data_access(self):
        env = dict(os.environ); env.pop('SLURM_JOB_ID', None); env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        for script in ('run.py','run_native.py'):
            args = [sys.executable,'scripts/program_budget/'+script,'--storage-root','missing','--run-id','tiny','--expected-source','x']
            if script == 'run.py':
                for prefix in ('raw','baseline','kang','baron','pancreas','profile','coherent','program'):
                    args += ['--'+prefix+'-input','missing','--'+prefix+'-status','missing']
            else:
                args += ['--dataset','cellbench']
            result = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('requires Slurm', result.stderr)


if __name__ == '__main__': unittest.main()
