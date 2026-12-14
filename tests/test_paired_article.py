"""Evaluation-cluster invariants for paired appendix sensitivity."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/paper_drafts'))
from paired_revision.analysis import paired_draws, evaluate, table, DATASETS, METHODS


def test_condition_and_technical_rows_remain_together_with_original_weights():
    errors = np.array([[.04, .09, .01], [.01, .16, .04], [.09, .04, .16], [.16, .01, .09]])
    weights = np.array([.1, .3, .2, .4])
    result = paired_draws(errors, weights, ['donor1', 'donor1', 'donor2', 'donor2'], repeats=80, seed=17)
    # Collapsing all rows within a donor must preserve every paired effect.
    collapsed = np.stack([weights[:2] @ errors[:2] / .4, weights[2:] @ errors[2:] / .6])
    expected = paired_draws(collapsed, [.4, .6], ['donor1', 'donor2'], repeats=80, seed=17)
    assert result['draw_sha256'] == expected['draw_sha256']
    assert np.allclose(result['RMSE'], expected['RMSE'], atol=1e-14)
    assert np.allclose(result['delta_RMSE_quantiles'], expected['delta_RMSE_quantiles'], atol=1e-14)
    # Comparator order cannot change the shared draw matrix or paired effects.
    reordered = paired_draws(errors[:, [0, 2, 1]], weights, ['a', 'a', 'b', 'b'], repeats=80, seed=17)
    assert reordered['draw_sha256'] == result['draw_sha256']
    assert np.allclose(reordered['delta_RMSE_quantiles'][::-1], result['delta_RMSE_quantiles'])


def test_incomplete_or_duplicate_observations_fail_before_reporting():
    with pytest.raises(ValueError, match='unit-sum'):
        paired_draws([[.1, .2], [.2, .1]], [.5, .4], ['a', 'b'])
    row = {'dataset': 'baron', 'method': 'shared_count4', 'fold': 'd1', 'sample_id': 's1', 'type': 't1'}
    with pytest.raises(ValueError, match='Duplicate'):
        evaluate([row, row], {}, [])


def test_interval_brackets_cannot_be_parsed_as_optional_line_spacing():
    rows = [{'dataset': d, 'method': m, 'delta_RMSE': -.001,
             'range_low': -.002, 'range_high': .001}
            for d in DATASETS for m in list(METHODS.values())[1:]]
    cells = table(rows).split(r'\shortstack[r]')[1:]
    assert len(cells) == 36
    for cell in cells:
        content = cell.split(' & ')[0].split(r'\\[3pt]')[0]
        assert r'\\[' not in content
        assert r'\\{[-0.200, 0.100]}' in content
