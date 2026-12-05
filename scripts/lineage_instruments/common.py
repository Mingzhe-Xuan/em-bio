"""Observation-only evaluation of fixed instrument families and unchanged solvers."""
import importlib.util
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.lineage_instruments import InstrumentSettings,bounded_clone_pairs
from emfm.models.lineage_operator import OperatorSettings,clone_pair_matrices,fit_pair_operator
from emfm.models.lineage_raw_pairs import RawPairSettings,fit_raw_pairs
from emfm.models.lineage_temporal import fit_temporal_moment_control


def prior_module(relative,name):
    path=Path(__file__).resolve().parents[1]/relative
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def load_observations(path):
    return prior_module('lineage_raw_pairs/data.py','bounded_observation_reader').load_observed_snapshots(path)


def tables(observations,variant):
    if variant['id']=='raw':
        pairs=[clone_pair_matrices(observations[0],observations[i]) for i in (1,2)]
    else:
        settings=InstrumentSettings(**variant['settings'])
        pairs=[bounded_clone_pairs(observations[0],observations[i],settings=settings) for i in (1,2)]
    if not np.array_equal(pairs[0]['G'],pairs[1]['G']):raise ValueError('Shared early union Gram required')
    return pairs


def evaluate_observations(observations,variant,lags,raw_settings):
    """No truth, initial sizes, capture or biological rates enter this API."""
    tick=perf_counter();pairs=tables(observations,variant);statistic_seconds=perf_counter()-tick
    G=pairs[0]['G'];H=np.array([p['H'] for p in pairs])
    tick=perf_counter()
    working=fit_raw_pairs(G,H,lags,optimizer='direct',settings=RawPairSettings(**{**raw_settings,
        'gram_model':'joint','gram_weighting':'upper_once'}))
    working_seconds=perf_counter()-tick
    tick=perf_counter()
    operators=[fit_pair_operator(G,H[i],lags[i],settings=OperatorSettings(capture_model='fixed_type_bias_times_time_scalar')) for i in range(2)]
    moment=(fit_temporal_moment_control([r['observable_operator'] for r in operators],lags)
            if all('observable_operator' in r for r in operators) else {'status':'operator_unavailable','spectral_gap':None})
    moment_seconds=perf_counter()-tick
    diagnostic=[{key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in p.items()} for p in pairs]
    return [
        {'solver':'working-direct','seconds':working_seconds,'statistic_seconds':statistic_seconds,'fit':working,'pair_diagnostics':diagnostic},
        {'solver':'full-operator-moment','seconds':moment_seconds,'statistic_seconds':statistic_seconds,'fit':moment,'pair_diagnostics':diagnostic,
         'operator_diagnostics':operators}]
