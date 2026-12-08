"""Mechanical resource derivation and validation; no model or biological data."""
import gzip,hashlib,io,json,os,re,tarfile
from pathlib import Path,PurePosixPath


MAX_LIBRARY=128*2**20
MAX_PACKAGE=128*2**20
ALGORITHM='official-deb-selected-elf-gzip-v1'


def derivation_directory_mode(platform):
    # Windows 0700 creates an owner-only DACL across local tool identities.
    return 0o777 if platform=='nt' else 0o700


def digest(data):return hashlib.sha256(data).hexdigest()


def selected_names(version):
    if not isinstance(version,str) or not re.fullmatch(r'[0-9]+(?:\.[0-9]+){2}',version):
        raise ValueError('Exact numeric native driver version required')
    return ('libcuda.so.'+version,'libnvidia-ml.so.'+version,
            'libnvidia-pkcs11.so.'+version,'libnvidia-pkcs11-openssl3.so.'+version)


def checked_elf(data):
    if (len(data)<64 or data[:6]!=b'\x7fELF\x02\x01' or int.from_bytes(data[18:20],'little')!=62):
        raise ValueError('Verified regular x86_64 ELF64 library required')


def ar_members(package,spec):
    package=Path(package)
    if (package.is_symlink() or package.stat().st_size!=spec['size'] or not 0<spec['size']<=MAX_PACKAGE):
        raise ValueError('Bounded exact official parent package size required')
    data=package.read_bytes()
    if digest(data)!=spec['sha256'] or data[:8]!=b'!<arch>\n':raise ValueError('Full official parent package SHA and ar header required')
    result={};offset=8
    while offset<len(data):
        header=data[offset:offset+60]
        if len(header)!=60 or header[58:]!=b'`\n':raise ValueError('Complete Debian ar header required')
        try:name=header[:16].decode('ascii').strip().rstrip('/');size=int(header[48:58])
        except (UnicodeDecodeError,ValueError) as exc:raise ValueError('Valid bounded ar member required') from exc
        offset+=60
        if size<0 or offset+size>len(data) or name in result:raise ValueError('Complete unique bounded ar members required')
        result[name]=data[offset:offset+size];offset+=size+size%2
    if offset!=len(data) or result.get('debian-binary')!=b'2.0\n':raise ValueError('Complete Debian binary package required')
    return result


def member_tar(name,data):
    if name.endswith('.zst'):
        import zstandard
        return tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)),mode='r|')
    return tarfile.open(fileobj=io.BytesIO(data),mode='r:*')


def checked_parent_identity(members,spec):
    candidates=[n for n in members if n.startswith('control.tar.')]
    if len(candidates)!=1:raise ValueError('One original Debian control archive required')
    text=None
    with member_tar(candidates[0],members[candidates[0]]) as tar:
        for m in tar:
            if m.name.removeprefix('./')=='control':
                if text is not None or not m.isfile() or m.size>65536:raise ValueError('One regular bounded control descriptor required')
                text=tar.extractfile(m).read().decode('utf-8')
    if text is None:raise ValueError('Official Debian package control descriptor required')
    fields={}
    for line in text.splitlines():
        if line and not line[0].isspace() and ': ' in line:
            key,value=line.split(': ',1)
            if key in fields:raise ValueError('Unique original package identity fields required')
            fields[key]=value
    if any(fields.get(k)!=v for k,v in [('Package',spec['package']),('Version',spec['package_version']),('Architecture','amd64')]):
        raise ValueError('Exact official package/version/architecture required')


def parent_record(spec):
    return {k:spec[k] for k in ['package','package_version','size','sha256','kernel_driver']}


def derive(package,output,spec):
    """Opaque local resource unpacking only, following full publisher-SHA validation."""
    members=ar_members(package,spec);checked_parent_identity(members,spec)
    names=selected_names(spec['kernel_driver']);wanted={'usr/lib/x86_64-linux-gnu/'+n:n for n in names}
    candidates=[n for n in members if n.startswith('data.tar.')]
    if len(candidates)!=1:raise ValueError('One original data archive required')
    data={}
    with member_tar(candidates[0],members[candidates[0]]) as tar:
        for m in tar:
            path=m.name.removeprefix('./')
            if path not in wanted:continue
            name=wanted[path]
            if name in data or not m.isfile() or not 64<=m.size<=MAX_LIBRARY:
                raise ValueError('One bounded regular original selected library required')
            raw=tar.extractfile(m).read()
            if len(raw)!=m.size:raise ValueError('Complete original selected library required')
            checked_elf(raw);data[name]=raw
    if set(data)!=set(names):raise ValueError('Every exact selected official library required; no path guessing')
    output=Path(output)
    if output.exists() or output.is_symlink():raise FileExistsError('Refuse overwriting a previous asset derivation')
    output.mkdir(parents=True,mode=derivation_directory_mode(os.name));files={}
    for name in names:
        compressed=gzip.compress(data[name],compresslevel=6,mtime=0);filename=name+'.gz'
        (output/filename).write_bytes(compressed)
        files[name]={'compressed_file':filename,'compressed_size':len(compressed),'compressed_sha256':digest(compressed),
                     'size':len(data[name]),'sha256':digest(data[name])}
    manifest={'schema_version':1,'algorithm':ALGORITHM,'parent':parent_record(spec),'files':files,
        'child_hashes_independently_published':False,'whole_parent_publisher_hash_verified_before_derivation':True,
        'jit_compiler_libraries_included':False,'scope':'Optional basic CUDA/NVML userspace; actual GPU validation required, no compiler/JIT claim'}
    (output/'asset-manifest.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
    return manifest


def validate_assets(root,manifest,spec):
    root=Path(root)
    if (root.is_symlink() or manifest.get('schema_version')!=1 or manifest.get('algorithm')!=ALGORITHM
            or manifest.get('parent')!=parent_record(spec) or not manifest.get('whole_parent_publisher_hash_verified_before_derivation')
            or manifest.get('child_hashes_independently_published') is not False or manifest.get('jit_compiler_libraries_included') is not False
            or set(manifest.get('files',{}))!=set(selected_names(spec['kernel_driver']))):
        raise ValueError('Exact derived-resource scope, original parent identity and complete allowlist required')
    answer={}
    for name,a in manifest['files'].items():
        if (a['compressed_file']!=name+'.gz' or PurePosixPath(name).name!=name or not 64<=a['size']<=MAX_LIBRARY
                or not 1<=a['compressed_size']<=MAX_LIBRARY):raise ValueError('Bounded basename-only library asset required')
        p=root/a['compressed_file']
        if p.is_symlink() or not p.is_file() or p.stat().st_size!=a['compressed_size']:raise ValueError('Exact regular compressed payload required')
        compressed=p.read_bytes()
        if digest(compressed)!=a['compressed_sha256']:raise ValueError('Exact compressed transfer SHA required')
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:raw=stream.read(a['size']+1)
        except (OSError,EOFError) as exc:raise ValueError('Complete bounded gzip library required') from exc
        if len(raw)!=a['size'] or digest(raw)!=a['sha256']:raise ValueError('Exact decompressed library size and SHA required')
        checked_elf(raw);answer[name]=raw
    return answer


def install_assets(root,manifest,library,spec):
    files=validate_assets(root,manifest,spec);library=Path(library)
    if library.exists() or library.is_symlink():raise FileExistsError('Refuse overwriting an existing runtime library')
    library.mkdir(parents=True,mode=0o700)
    for name,raw in files.items():(library/name).write_bytes(raw)
    for stem in ['libcuda','libnvidia-ml']:
        (library/(stem+'.so.1')).symlink_to(stem+'.so.'+spec['kernel_driver'])
        (library/(stem+'.so')).symlink_to(stem+'.so.1')
    return {'parent_package_sha256':spec['sha256'],'kernel_driver':spec['kernel_driver'],
            'library_scope':manifest['scope'],'jit_compiler_libraries_included':False}
