"""Strict versioned-response, resumable-prefix and opaque HDF5 contracts."""
import re


def response_contract(text,asset,offset=None):
    status=None;headers={}
    for line in text.splitlines():
        match=re.match(r'^HTTP/\S+\s+(\d{3})',line)
        if match:status=int(match.group(1));headers={}
        elif ':' in line:
            key,value=line.split(':',1);headers[key.strip().lower()]=value.strip()
    if headers.get('etag')!=asset['etag'] or headers.get('content-encoding','identity')!='identity':raise ValueError('Exact author ETag and untransformed bytes required')
    expected=asset['size']
    if offset is None:
        if status!=200 or int(headers.get('content-length',-1))!=expected or headers.get('accept-ranges')!='bytes':raise ValueError('Exact direct HEAD size/version/range support required')
    elif status==206:
        match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',headers.get('content-range',''))
        if not match or tuple(map(int,match.groups()))!=(offset,expected-1,expected) or int(headers.get('content-length',-1))!=expected-offset:
            raise ValueError('Exact resumed full suffix range required')
    elif not (status==200 and offset==0 and int(headers.get('content-length',-1))==expected):
        raise ValueError('Full response or exact resumed suffix required')
    return {'http_status':status,'etag':headers['etag'],'content_length':int(headers['content-length']),
        'content_range':headers.get('content-range')}


def resume_offset(partial,marker,asset,sha256_file):
    if marker.get('asset')!=asset:raise ValueError('Exact prior asset identity required')
    if not partial.exists():
        if marker.get('prefix_bytes',0):raise ValueError('Recorded prefix disappeared; refuse silent restart')
        return 0
    if partial.is_symlink() or not partial.is_file() or partial.stat().st_size>asset['size']:raise ValueError('Owned unlinked bounded prefix required')
    size=partial.stat().st_size
    if marker.get('prefix_bytes')!=size or marker.get('prefix_sha256')!=sha256_file(partial):raise ValueError('Saved complete prefix SHA/size required before resume')
    if size and marker.get('state') not in ('partial_from_verified_response','validated_opaque_asset'):raise ValueError('Unverified response prefix cannot be resumed automatically')
    return size


def expression_schema(handle):
    if not all(key in handle for key in ('obs','var','X')):raise ValueError('Readable AnnData structure required before final adoption')
    result={'top_level_keys':list(handle.keys()),'obs_columns':list(handle['obs'].keys()),
        'expression_values_read':False,'raw_count_units_confirmed':False,'containers':{}}
    paths=['X']+(['raw/X'] if 'raw' in handle and 'X' in handle['raw'] else [])
    if 'layers' in handle:paths+=['layers/'+name for name in handle['layers'].keys()]
    for path in paths:
        node=handle[path];encoding=node.attrs.get('encoding-type','')
        info={'encoding_type':encoding.decode() if isinstance(encoding,bytes) else str(encoding)}
        if hasattr(node,'dtype'):info.update(dtype=str(node.dtype),shape=list(node.shape))
        else:
            info.update(shape=[int(v) for v in node.attrs.get('shape',[])],keys=list(node.keys()))
            if 'data' in node:info.update(data_dtype=str(node['data'].dtype),stored_nonzeros=int(node['data'].shape[0]))
        result['containers'][path]=info
    return result
