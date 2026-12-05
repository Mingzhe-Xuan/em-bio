"""Explicit bounded disk reservation for one fixed cancer-domain publisher model."""


def cancer_recovery_budget(plan,asset,free_bytes):
    fields=('weight_size','reserve_bytes','artifact_allowance_bytes','scratch_bytes','maximum_simultaneous_models')
    if (plan['schema_version']!=1 or any(type(plan[k]) is not int or plan[k]<1 for k in fields)
            or type(free_bytes) is not int or free_bytes<0 or plan['maximum_simultaneous_models']!=1
            or plan['weight_filename']!=asset['filename'] or plan['weight_size']!=asset['size']
            or plan['weight_sha256']!=asset['sha256'] or asset['filename']!='model.safetensors'
            or plan['weight_size']!=417571156
            or plan['weight_sha256']!='827738139bfed4bafa9d1f3df7c6146da2e3b85f7225076adc32c6eda0ba4357'
            or plan['reserve_bytes']<4*1024**3 or plan['artifact_allowance_bytes']<512*1024**2
            or plan['scratch_bytes']<64*1024**2):
        raise ValueError('Exact single cancer publisher asset and complete bounded reservation required')
    growth=2*asset['size']+plan['artifact_allowance_bytes']+plan['scratch_bytes']
    required=plan['reserve_bytes']+growth
    if free_bytes<required:raise ValueError('Insufficient space for full resource copies/artifacts above declared reserve')
    return {'free_bytes':free_bytes,'maximum_additional_bytes':growth,'required_free_bytes':required,
        'reserve_bytes':plan['reserve_bytes'],'minimum_remaining_bytes':free_bytes-growth,
        'scope':'Conservative whole-part-cache plus assembled-model bound; partial existing reuse is not subtracted'}


def original316_recovery_budget(plan,asset,free_bytes,*,verified_existing_bytes=0):
    fields=('weight_size','reserve_bytes','artifact_allowance_bytes','scratch_bytes','model_copy_count')
    if (plan['schema_version']!=1 or any(type(plan[k]) is not int or plan[k]<1 for k in fields)
            or type(free_bytes) is not int or free_bytes<0 or type(verified_existing_bytes) is not int
            or not 0<=verified_existing_bytes<=1265455076 or plan['model_copy_count']!=1
            or plan['weight_filename']!=asset['filename'] or asset['filename']!='model.safetensors'
            or plan['weight_size']!=asset['size'] or plan['weight_size']!=1265455076
            or plan['weight_sha256']!=asset['sha256']
            or plan['weight_sha256']!='965ceccea81953d362081ef3843560a0e4fef88d396c28017881f1e94b1246f3'
            or plan['reserve_bytes']<4*1024**3 or plan['artifact_allowance_bytes']<256*1024**2
            or plan['scratch_bytes']<64*1024**2):
        raise ValueError('Exact original316 publisher asset and single-copy reservation required')
    growth=asset['size']-verified_existing_bytes+plan['artifact_allowance_bytes']+plan['scratch_bytes']
    required=plan['reserve_bytes']+growth
    if free_bytes<required:raise ValueError('Insufficient actual space for original316 model and native evidence above reserve')
    return {'free_bytes':free_bytes,'verified_existing_bytes':verified_existing_bytes,'maximum_additional_bytes':growth,
            'required_free_bytes':required,'reserve_bytes':plan['reserve_bytes'],'minimum_remaining_bytes':free_bytes-growth,
            'scope':'One incoming/formal inode, atomically renamed after full publisher SHA; prefix subtraction requires independent successful full-prefix SHA verification. No second model copy or unrelated resource allowance.'}


def bounded_output_reservation(plan,kind,estimated_bytes,free_bytes):
    fields=('reserve_bytes','baseline_free_bytes','maximum_phase_growth_bytes','maximum_single_output_bytes','scratch_bytes')
    allowed={'pseudomixture-control','native-pseudomixture-control','native-reference-control','partial-gate-screen','pseudomixture-evidence','cancer-evidence'}
    if (plan['schema_version']!=1 or any(type(plan[k]) is not int or plan[k]<1 for k in fields)
            or set(plan['allowed_kinds'])!=allowed or kind not in allowed
            or plan['reserve_bytes']<4*1024**3 or plan['scratch_bytes']<64*1024**2
            or plan['maximum_phase_growth_bytes']>3*1024**3 or plan['maximum_single_output_bytes']>1024**3
            or plan['baseline_free_bytes']!=8045084672 or type(estimated_bytes) is not int
            or not 0<=estimated_bytes<=plan['maximum_single_output_bytes'] or type(free_bytes) is not int or free_bytes<0):
        raise ValueError('Exact bounded persistent output phase, scope and nonnegative byte estimate required')
    reserve=max(plan['reserve_bytes'],plan['baseline_free_bytes']-plan['maximum_phase_growth_bytes'])
    required=reserve+2*estimated_bytes+plan['scratch_bytes']
    if free_bytes<required:raise ValueError('Insufficient actual free space above bounded persistent output reserve')
    return {'kind':kind,'reserve_bytes':reserve,'estimated_output_bytes':estimated_bytes,
        'required_free_bytes':required,'free_bytes':free_bytes,'maximum_phase_growth_bytes':plan['maximum_phase_growth_bytes'],
        'scope':'Fixed phase free-space floor plus double estimated output and scratch; package actual-size checks still required'}
