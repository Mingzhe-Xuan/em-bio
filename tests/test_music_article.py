"""Tests for inference uncertainty and publication input separation."""
import importlib.util
from pathlib import Path
import statistics
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/paper_drafts'))
from music_revision.data import main_export, encode_tsv, retain


class ArticleEvidenceTest(unittest.TestCase):
    def test_dataset_average_sd_preserves_seed_pairing(self):
        datasets = ['gse220605', 'baron', 'kang']
        old = [{'dataset': d, 'method': m, 'RMSE': .01*(i+1), 'RMSE_x100': i+1,
                'initialization_SD': '', 'scope': 'frozen'}
               for i, m in enumerate(['GPGA', 'RNA-Sieve', 'BayesPrism'] + [f'M{j}' for j in range(8)]) for d in datasets]
        collection = []
        for method in ['music', 'music2-t']:
            for i, d in enumerate(datasets):
                values = [[.08, .09, .10], [.10, .09, .08], [.09, .09, .09]][i] if method == 'music2-t' else [.08]
                collection.append({'dataset': d, 'method': method, 'expected_folds': 1,
                                   'seeds': [{'seed': j, 'finite_folds': 1, 'budget_RMSE': v} for j,v in enumerate(values)],
                                   'budget_RMSE_mean': statistics.mean(values),
                                   'budget_RMSE_sd': statistics.stdev(values) if len(values)>1 else None})
        exported = {'main-results.tsv': encode_tsv(old, list(old[0]))}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root/'tables').mkdir()
            main_export(exported, {'main-results': collection}, root)
            line = next(x for x in (root/'tables/main.tex').read_text().splitlines() if x.startswith('MuSiC2-T &'))
            # Opposite per-dataset fluctuations cancel within each seed's mean.
            self.assertTrue(line.endswith(r'9.00 $\pm$ 0.00\\'))
            self.assertIn(r'9.00 $\pm$ 1.00', line)

    def test_paper_scope_preserves_nested_seed_records(self):
        value = [{'dataset': 'cellbench', 'seeds': [1, 2, 3]},
                 {'dataset': 'kang', 'seeds': [{'seed': 1, 'RMSE': .2}, {'seed': 2, 'RMSE': .3}]}]
        result = retain(value)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['seeds'], value[1]['seeds'])
        self.assertEqual(len(value), 2)


if __name__ == '__main__': unittest.main()
