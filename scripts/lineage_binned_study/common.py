"""Source-pinned prior readers/generator and observation-only variant adapters."""
import importlib.util
from pathlib import Path
from time import perf_counter
import numpy as np
from emfm.models.lineage_consistency import ConsistencySettings,diagnose_common_operator
from emfm.models.lineage_count_instruments import CountBinSettings,count_bin_contributions
from emfm.models.lineage_moment_diagnostics import MomentDiagnosticSettings,diagnose_moment_contributions


def prior_module(name):
    path=Path(__file__).resolve().parents[1]/'lineage_consistency'/(name+'.py')
    spec=importlib.util.spec_from_file_location('binned_prior_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def load_observed_pair(path):return prior_module('observations').load_pair(path)


def parent_observation_path(meta,paths):
    family=meta['family'];dataset=meta['dataset_id']
    if family in ('temporal','bounded'):
        prefix=family+'::'
        if not dataset.startswith(prefix):raise ValueError('Exact parent dataset prefix required')
        name=dataset[len(prefix):]
    elif family=='new-memory':family='consistency';name=dataset
    else:raise ValueError('Unknown original dataset family')
    if Path(name).name!=name or '/' in name or '\\' in name:raise ValueError('Flat original dataset filename required')
    return paths[family]/(name+'.npz')


def evaluate_pair(X,Y,variant,diagnostic_settings):
    """No true regime, initial size, capture or branching rates enter this API."""
    started=perf_counter()
    if variant['family']=='original_smooth':
        answer=diagnose_common_operator(X,Y,settings=ConsistencySettings(**{**diagnostic_settings,**variant['settings']}))
        answer['bootstrap_reference_tail_fraction']=answer['p_value']
        moment_info={'family':'original_smooth','existing_entry_point_unchanged':True}
    elif variant['family']=='count_bins':
        G,H,moment_info=count_bin_contributions(X,Y,settings=CountBinSettings(**variant['settings']))
        answer=diagnose_moment_contributions(G,H,
            sampling_declaration_supported=moment_info['identity_applicable_if_sampling_assumptions_hold'],
            settings=MomentDiagnosticSettings(**diagnostic_settings))
    else:raise ValueError('Unknown fixed instrument family')
    return {**answer,'variant':variant['id'],'moment_metadata':moment_info,'seconds':perf_counter()-started}


def assert_original_replay(answer,prior):
    for key in ('status','p_value','statistic','reject_common_operator_at_alpha','bootstrap_statistics'):
        if answer[key]!=prior[key]:raise ValueError('Exact original diagnostic replay required: '+key)


def confirmation_design(parent_design,scenario,confirmation):
    if scenario['regime_source']=='parent_memory':return parent_design
    if scenario['regime_source']=='common_rates':
        return {**parent_design,'regime_rates':[confirmation['common_rates'],confirmation['common_rates']]}
    raise ValueError('Unknown regime source')
