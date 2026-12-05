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
