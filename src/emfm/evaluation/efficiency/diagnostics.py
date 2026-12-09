"""Complete predeclared diagnostic coverage before repeated profiling."""
import re


def check_runtime_modes(scope,config,layout,blade_stochastic,state_lora_stochastic=False,native_extension_profile=None,native_extension_protocol_sha256=None):
    if 'geneformer-original316|frozen' in scope:
        if (native_extension_profile!='original316-v1' or not isinstance(native_extension_protocol_sha256,str)
                or not re.fullmatch(r'[0-9a-f]{64}',native_extension_protocol_sha256) or not layout.get('original316_model_directory')
                or config.get('native_extension_profile')!=native_extension_profile
                or config.get('native_extension_protocol_sha256')!=native_extension_protocol_sha256
                or config.get('native_extension_model_directory')!=layout.get('original316_model_directory')):
            raise ValueError('The exact original316 extension must pass its prior diagnostic')
    if any(m.startswith('state') for m in scope):
        if config.get('state_query_mode','independent-query')!=layout.get('state_query_mode','independent-query'):
            raise ValueError('The exact State query implementation must pass its prior diagnostic')
    if 'blade-source-panel-rna' in scope:
        if config.get('explicit_blade_stochastic_profile',False)!=blade_stochastic:
            raise ValueError('The exact BLADE validation contract must pass its prior diagnostic')
    if any(m in ['state100m|lora','state600m|lora'] for m in scope):
        if config.get('explicit_state_lora_stochastic_profile',False)!=state_lora_stochastic:
            raise ValueError('The exact State LoRA refit contract must pass its prior diagnostic')


def check_coverage(batches,methods,workloads):
    if not methods or len(set(methods))!=len(methods):raise ValueError('Unique full requested timing method coverage required')
    expected={(m,w['dataset'],w['fold']) for m in methods for w in workloads};seen=set();censored=[]
    for scope,config,rows in batches:
        if (len(scope)!=len(set(scope)) or not set(scope)<=set(methods) or config.get('diagnostic_only') is not True
                or config.get('diagnostic_mode')!='warm' or config['workloads']!=workloads
                or not set(scope)<=set(config['methods'])):
            raise ValueError('Exact prior full-workload warm diagnostic and declared method scope required')
        selected=[r for r in rows if r['method'] in scope]
        required={(m,w['dataset'],w['fold']) for m in scope for w in workloads}
        keys=[(r['method'],r['dataset'],r['fold']) for r in selected]
        if len(keys)!=len(set(keys)) or set(keys)!=required or seen&set(keys):
            raise ValueError('Every declared method/query diagnostic exactly once, no successful subset allowed')
        for row,key in zip(selected,keys):
            replay=row.get('replay',{})
            if not row['process']['complete'] or row.get('mode')!='warm':raise ValueError('Every full diagnostic process must complete')
            stochastic=(key[0]=='blade-source-panel-rna' and config.get('explicit_blade_stochastic_profile') is True
                and replay.get('stochastic_contract_and_RNA_readout_verified') is True)
            state_refit=(key[0] in ['state100m|lora','state600m|lora'] and config.get('explicit_state_lora_stochastic_profile') is True
                and replay.get('state_lora_budget_and_native_readout_verified') is True
                and replay.get('original_independent_refit_probe_verified') is True)
            if not (replay.get('prediction_replay_passed') is True or stochastic or state_refit):
                raise ValueError('Numerical replay or explicit source-verified stochastic contract required')
            if row.get('replay_error'):raise ValueError('No ignored selection/replay failure allowed')
            if not row['accepted']:
                if replay.get('original_qualified') is not False:raise ValueError('Qualified diagnostic cannot be replaced by a failed timing')
                censored.append(key)
        seen.update(keys)
    if seen!=expected:raise ValueError('All predeclared timing methods and both original folds must be covered')
    return {'complete_declared_diagnostic_coverage':True,'method_query_pairs':len(seen),
        'original_unqualified_pairs_to_remain_censored':censored,'successful_subset_used':False}
