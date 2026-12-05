"""Optional structural view of exactly the requested observation fields."""


def required_obs_schema(handle, names):
    if not names or len(set(names)) != len(names) or any(not isinstance(name, str) or not name or '/' in name for name in names):
        raise ValueError('Distinct literal obs field names required')
    obs = handle['obs']
    result = {'schema_scope': 'required_obs_only', 'columns_inspected': list(names),
              'all_obs_columns_enumerated': False, 'expression_structure_inspected': False,
              'expression_values_read': False, 'raw_count_units_confirmed': False, 'nodes': {}}
    for name in names:
        if name not in obs:
            raise ValueError('Required observation column missing: ' + name)
        node = obs[name]
        encoding = node.attrs.get('encoding-type', '')
        info = {'encoding_type': encoding.decode() if isinstance(encoding, bytes) else str(encoding)}
        if hasattr(node, 'dtype'):
            info.update(dtype=str(node.dtype), shape=list(node.shape))
        else:
            for child in ('codes', 'categories', 'values', 'mask'):
                if child in node:
                    info[child] = {'dtype': str(node[child].dtype), 'shape': list(node[child].shape)}
        result['nodes'][name] = info
    return result
