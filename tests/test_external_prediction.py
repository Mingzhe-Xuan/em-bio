import copy
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from emfm.data.download import sha256_file
from emfm.data.external_prediction import external_nested_fold, load_native_cohort_cache, validate_external_protocol
from emfm.data.prediction_task import validate_task_requests


class ExternalPredictionTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        for line in ('A549', 'MCF7'):
            for dose in (0, 10, 100, 1000, 10000):
                for rep in ('rep1', 'rep2'):
                    for _ in range(10):
                        i = len(self.records)
                        self.records.append(dict(cell_id=f'c{i}', h5ad_row=500+i*3,
                            drug='control' if dose == 0 else 'source drug', accepted=True,
                            catalog_number='S0000' if dose == 0 else 'S1030', cell_line=line,
                            dose_encoded=dose, replicate=rep, culture_unit=f'{line}_{dose}_{rep}'))
        rng = np.random.default_rng(34)
        self.counts = sparse.csr_matrix(rng.poisson(4, size=(200, 12)))
        self.embeddings = rng.normal(size=(200, 2058)).astype(np.float32)
        self.genes = dict(symbols=np.array([f'G{i}' for i in range(12)]), original_var_indices=np.arange(12)*2)

    def build(self, counts=None, embeddings=None, minimum=5, cap=None):
        return external_nested_fold(self.counts if counts is None else counts,
            self.embeddings if embeddings is None else embeddings, self.genes, self.records,
            'S1030', 'A549', 100, 1000, min_cells_per_replicate=minimum, min_replicates=2,
            genes_budget=8, dimensions=3, cells_per_condition_replicate=cap)

    def test_nested_whole_doses_units_lines_and_global_axes(self):
        payloads, audit = self.build()
        self.assertTrue(audit['eligible'])
        inner, val = payloads['inner']; outer, query = payloads['outer']
        self.assertEqual(set(inner['doses']), {0, 10, 10000})
        self.assertEqual(set(outer['doses']), {0, 10, 1000, 10000})
        self.assertEqual(set(query['doses']), {100})
        self.assertTrue(set(outer['culture_units']).isdisjoint(query['culture_units']))
        self.assertTrue(all(x.startswith('A549_') for x in outer['culture_units']))
        np.testing.assert_array_equal(outer['original_rows'], 500 + outer['cohort_rows']*3)
        np.testing.assert_array_equal(outer['original_var_indices'], outer['feature_indices']*2)
        self.assertNotIn('embeddings', query)
        self.assertNotIn('embeddings', val)

    def test_query_rna_and_embeddings_cannot_change_training(self):
        payloads, _ = self.build()
        query_rows = np.flatnonzero(np.isin([r['dose_encoded'] for r in self.records], [100, 1000]))
        values = self.counts.toarray(); values[query_rows, 0] += 1000
        emb = self.embeddings.copy(); emb[query_rows] = np.nan
        changed, _ = self.build(sparse.csr_matrix(values), emb)
        for key in payloads['inner'][0]:
            np.testing.assert_array_equal(payloads['inner'][0][key], changed['inner'][0][key], err_msg=key)
        self.assertFalse(np.array_equal(payloads['inner'][1]['genes'], changed['inner'][1]['genes']))

    def test_insufficient_replicates_excluded_before_feature_fit(self):
        with patch('emfm.data.external_prediction.make_prediction_payload', side_effect=AssertionError('must not fit')):
            payloads, audit = self.build(minimum=11)
        self.assertEqual(payloads, {})
        self.assertFalse(audit['eligible'])
        self.assertEqual(len(audit['ineligible_conditions']), 5)

    def test_budget_is_reproducible_nested_and_caps_training_validation_only(self):
        small, _ = self.build(cap=5); repeat, _ = self.build(cap=5); larger, _ = self.build(cap=8)
        complete, _ = self.build()
        for stage in ('inner', 'outer'):
            for key in small[stage][0]:
                np.testing.assert_array_equal(small[stage][0][key], repeat[stage][0][key], err_msg=key)
            self.assertTrue(set(small[stage][0]['cohort_rows']) <= set(larger[stage][0]['cohort_rows']))
        self.assertEqual(len(small['inner'][0]['genes']), 30)
        self.assertEqual(len(small['inner'][1]['genes']), 10)
        self.assertEqual(len(small['outer'][0]['genes']), 40)
        np.testing.assert_array_equal(small['outer'][1]['original_rows'], complete['outer'][1]['original_rows'])
        with self.assertRaisesRegex(ValueError, 'eligibility threshold'):self.build(cap=4)

    def test_task_requests_allow_legacy_and_verified_external_pairs_refuse_unsafe_or_unknown(self):
        complete = dict(commit='same', splits=[dict(drug=x, outer_dose=d, stage='outer')
            for x, d in [('Dex', 1), ('S1030_A549', 100)]])
        validate_task_requests({'commit': 'same'}, complete, ['Dex'], [1])
        validate_task_requests({'commit': 'same'}, complete, ['S1030_A549'], [100])
        for tasks, doses in [(['../Dex'], [1]), (['Dex'], [float('nan')]), (['Dex'], [1, 1]),
                             (['unknown'], [1]), (['S1030_A549'], [1]), (['Dex', 'Dex'], [1])]:
            with self.subTest(tasks=tasks, doses=doses), self.assertRaises(ValueError):
                validate_task_requests({'commit': 'same'}, complete, tasks, doses)

    def test_frozen_protocol_refuses_changed_budget_pair_or_selection_metric(self):
        profile=dict(schema_version=1, selection_metric='replicate-macro',
            preparation=dict(min_cells_per_replicate=20, cells_per_condition_replicate=50),
            holdout_pairs=[[100,1000],[1000,100]])
        arguments=dict(min_cells_per_replicate=20, cells_per_condition_replicate=50, outer_dose=100, validation_dose=1000)
        validate_external_protocol(profile, arguments)
        for changes in [dict(cells_per_condition_replicate=100),dict(outer_dose=10),dict(validation_dose=100)]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError,'frozen external protocol'):
                validate_external_protocol(profile, {**arguments, **changes})
        complete=dict(commit='same',splits=[dict(drug='Dex',outer_dose=1,stage='outer')])
        with self.assertRaisesRegex(ValueError,'Selection metric'):
            validate_task_requests(dict(commit='same',selection_metric='replicate-macro'),complete,['Dex'],[1],'pooled')


class NativeCacheTests(unittest.TestCase):
    setUp = ExternalPredictionTests.setUp

    def test_full_cache_integrity_identity_policy_and_partial_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); (base/'logs').mkdir(); out = base/'encoder'; out.mkdir()
            cohort = dict(config_sha256='cohort_hash', matrix_observed_sha256='matrix', commit='cohort_commit')
            config = dict(schema_version=1, commit='model_commit', job_id='fixture', max_cells=None,
                cohort_config_sha256='cohort_hash', data_sha256='matrix', cohort_commit='cohort_commit',
                gene_policy='all-human', input_representation='log1p')
            loading = dict(repository='arcinstitute/SE-600M', revision='5a9a80f44f7ce32ce57059933ef0d735d7c10ce5', strict_state_dict_loaded=True)
            (out/'config.json').write_text(json.dumps(config)); (out/'loading.json').write_text(json.dumps(loading))
            (base/'logs/job-fixture-status.json').write_text(json.dumps(dict(exit_code=0, source_commit='model_commit')))
            np.savez_compressed(out/'embeddings.npz', embeddings=self.embeddings,
                original_row_indices=[r['h5ad_row'] for r in self.records], cell_ids=[r['cell_id'] for r in self.records])
            mapped = np.array([True]*8+[False]*4)
            np.savez_compressed(out/'vocabulary.npz', source_symbols=self.genes['symbols'],
                input_mask=np.ones(12, dtype=bool), mapped_mask=mapped, mapped_original_var_indices=self.genes['original_var_indices'][mapped])
            done = dict(schema_version=1, commit='model_commit', job_id='fixture', partial_integration_only=False,
                config_sha256=sha256_file(out/'config.json'), loading_sha256=sha256_file(out/'loading.json'),
                input_gene_policy='all-human', input_format=dict(representation='log1p', library_normalization_applied=False, native_log_branch_supported=True),
                cells=200, source_cohort_cells=200, embedding_dimensions=2058,
                artifacts={name:dict(size=(out/name).stat().st_size, sha256=sha256_file(out/name))
                           for name in ['embeddings.npz', 'vocabulary.npz']})
            (out/'completed.json').write_text(json.dumps(done))
            prior = Path.cwd(); os.chdir(base)
            try:
                args = (out, self.records, self.genes, cohort, 'all-human')
                loaded, mask, *_ = load_native_cohort_cache(*args)
                np.testing.assert_array_equal(loaded, self.embeddings); self.assertTrue(mask.all())
                status_path=base/'logs/job-fixture-status.json'
                status_path.write_text(json.dumps(dict(exit_code=1, source_commit='model_commit')))
                with self.assertRaisesRegex(ValueError, 'independent exit'):load_native_cohort_cache(*args)
                status_path.write_text(json.dumps(dict(exit_code=0, source_commit='model_commit')))
                with self.assertRaisesRegex(ValueError, 'matched source'):
                    load_native_cohort_cache(out, self.records, self.genes, cohort, 'native-vocabulary')
                for change in [dict(partial_integration_only=True), dict(commit='other')]:
                    (out/'completed.json').write_text(json.dumps({**done, **change}))
                    with self.assertRaises(ValueError):load_native_cohort_cache(*args)
                (out/'completed.json').write_text(json.dumps(done))
                wrong = copy.deepcopy(self.records); wrong[0]['h5ad_row'] += 1
                with self.assertRaisesRegex(ValueError, 'alignment'):
                    load_native_cohort_cache(out, wrong, self.genes, cohort, 'all-human')
                with (out/'embeddings.npz').open('ab') as f:f.write(b'corrupt')
                with self.assertRaisesRegex(ValueError, 'integrity'):load_native_cohort_cache(*args)
            finally:
                os.chdir(prior)


class ExternalPredictionEntryTests(unittest.TestCase):
    setUp = ExternalPredictionTests.setUp

    def test_entry_writes_complete_nested_artifacts_and_shared_input_feature_axes(self):
        source = Path(__file__).resolve().parents[1]/'scripts/prepare_external_prediction.py'
        spec = importlib.util.spec_from_file_location('external_prediction_fixture_entry', source)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        cohort = (self.counts, self.genes, self.records,
            dict(configuration=dict(catalog_numbers=['S1030'], cell_lines=['A549', 'MCF7'])),
            dict(config_sha256='cohort', matrix_observed_sha256='matrix'))
        mask = np.array([True]*8+[False]*4)
        cache = (self.embeddings, mask, dict(input_representation='log1p'),
            dict(repository='arcinstitute/SE-600M', revision='verified'),
            dict(artifacts={'embeddings.npz':{'sha256':'embedding'}}, config_sha256='encoder'))
        argv = ['prepare', '--cohort-dir', 'cohort', '--embedding-dir', 'encoder', '--run-id', 'fixture',
            '--outer-dose', '100', '--validation-dose', '1000', '--min-cells-per-replicate', '5',
            '--min-replicates', '2', '--gene-policy', 'native-vocabulary', '--genes', '8', '--dimensions', '3']
        with tempfile.TemporaryDirectory() as directory:
            prior=Path.cwd(); os.chdir(directory)
            try:
                with patch.dict(os.environ, {'SLURM_JOB_ID':'test', 'EMFM_JOB_SOURCE_COMMIT':'test_commit'}), \
                        patch('sys.argv', argv), redirect_stdout(io.StringIO()), \
                        patch('emfm.data.external_cohort.load_prepared_cohort', return_value=cohort), \
                        patch('emfm.data.external_prediction.load_native_cohort_cache', return_value=cache):
                    module.main()
                output=Path('runs/prediction-data/fixture')
                config=json.loads((output/'config.json').read_text())
                done=json.loads((output/'completed.json').read_text())
                self.assertEqual(done['eligible_tasks'], 2)
                self.assertEqual(len(done['splits']), 4)
                validate_task_requests(config, done, ['S1030_A549', 'S1030_MCF7'], [100])
                for name, artifact in done['artifacts'].items():
                    self.assertEqual(sha256_file(output/name), artifact['sha256'])
                with np.load(output/'S1030_A549_100/inner_train.npz', allow_pickle=False) as train:
                    self.assertTrue(np.all(train['original_var_indices'] < 16))
                with np.load(output/'S1030_A549_100/outer_evaluation.npz', allow_pickle=False) as query:
                    self.assertNotIn('embeddings', query.files)
                    self.assertEqual(set(query['replicate_ids']), {'rep1', 'rep2'})
            finally:
                os.chdir(prior)
