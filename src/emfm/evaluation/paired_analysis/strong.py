"""Original input provenance for optional strong-neighbor readout comparisons."""


def validate_comparator(method,spec,record,input_spec):
    if (method not in ['dcq-positive-adaptation','mead-native-weighted','blend-default-full-rna','blade-source-panel-rna']
            or record.get('method')!=method or spec.get('method')!=method
            or record.get('source_commit')!=spec['source'] or record.get('job_id')!=spec['job_id']
            or record.get('input_manifest_sha256')!=input_spec['manifest_sha256']):
        raise ValueError('Exact original complete comparator and common input identity required')
    if method=='blade-source-panel-rna':
        if (spec.get('protocol_sha256') is not None or any(not spec.get(k) or record.get(k)!=spec[k]
                for k in ['parent_manifest_sha256','audit_manifest_sha256'])):
            raise ValueError('BLADE zero-refit readout requires both exact fitted parent and source-only RNA audit')
    elif (record.get('protocol_sha256')!=spec['protocol_sha256'] or not spec['protocol_sha256']
            or record.get('input_source')!=input_spec['source']):
        raise ValueError('Same exact original direct-run protocol and input source required')
