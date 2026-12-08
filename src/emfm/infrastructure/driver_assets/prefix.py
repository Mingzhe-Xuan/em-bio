"""Exact selected ELF recovery from a separately pinned canonical package prefix."""
import gzip,hashlib,os,signal,subprocess,tarfile
from pathlib import Path
from .resources import MAX_LIBRARY,MAX_PACKAGE,checked_elf,selected_names


def digest(data):return hashlib.sha256(data).hexdigest()


def checked_prefix(path,spec):
    p=Path(path);parent=spec['parent'];part=spec['prefix'];library=spec['library'];encoded=spec['gzip']
    if (spec.get('schema_version')!=1 or p.is_symlink() or not p.is_file()
            or not 0<part['size']<parent['size']<=MAX_PACKAGE or part['size']>32*2**20
            or p.stat().st_size!=part['size'] or not 64<=library['size']<=MAX_LIBRARY
            or library['name']!=selected_names(parent['kernel_driver'])[0]
            or library['member']!='usr/lib/x86_64-linux-gnu/'+library['name']
            or encoded['name']!=library['name']+'.gz'
            or not 0<=library['tar_offset']<library['tar_data_offset']<=2**20):
        raise ValueError('Bounded exact canonical package prefix and selected library identities required')
    data=p.read_bytes()
    if digest(data)!=part['sha256'] or data[:8]!=b'!<arch>\n':
        raise ValueError('Full canonical prefix SHA and Debian ar header required')
    offset=8;names=set()
    while offset+60<=len(data):
        header=data[offset:offset+60]
        if header[58:]!=b'`\n':raise ValueError('Complete canonical ar member header required')
        try:name=header[:16].decode('ascii').strip().rstrip('/');size=int(header[48:58])
        except (ValueError,UnicodeDecodeError) as e:raise ValueError('Valid canonical ar member required') from e
        offset+=60
        if name in names or size<0:raise ValueError('Unique nonnegative canonical ar members required')
        names.add(name)
        if name.startswith('data.tar.'):
            expected=spec['data_member']
            if (name!=expected['name'] or offset!=expected['offset'] or size!=expected['declared_size']
                    or offset>=len(data) or offset+size<len(data)):
                raise ValueError('Exact declared data-member extent required; prefix is not a complete package')
            return {'canonical_prefix_verified':True,'complete_parent_package_verified_here':False,
                    'prefix_size':len(data),'prefix_sha256':part['sha256'],'data_offset':offset}
        if offset+size>len(data):raise ValueError('Complete canonical pre-data ar members required')
        if name=='debian-binary' and data[offset:offset+size]!=b'2.0\n':raise ValueError('Debian2.0 prefix required')
        offset+=size+size%2
    raise ValueError('Canonical prefix must contain the original data member header')


def extract_library(stream,spec):
    expected=spec['library']
    if not 64<=expected['size']<=MAX_LIBRARY:raise ValueError('Bounded selected ELF size required')
    try:
        with tarfile.open(fileobj=stream,mode='r|') as archive:
            for member in archive:
                if member.name.removeprefix('./')==expected['member']:
                    if (not member.isfile() or member.size!=expected['size']
                            or member.offset!=expected['tar_offset'] or member.offset_data!=expected['tar_data_offset']):
                        raise ValueError('Exact original regular ELF member, offsets and size required')
                    raw=archive.extractfile(member).read()
                    if len(raw)!=expected['size'] or digest(raw)!=expected['sha256']:
                        raise ValueError('Complete original selected ELF SHA required')
                    checked_elf(raw);return raw
                if member.offset_data+member.size>expected['tar_offset']:
                    raise ValueError('Unexpected archive extent before the exact selected ELF')
    except (tarfile.TarError,EOFError,OSError) as e:
        raise ValueError('Incomplete or invalid selected-library tar stream') from e
    raise ValueError('Required original selected ELF absent from the decoded prefix')


def canonical_gzip(raw,spec):
    library=spec['library'];encoded=spec['gzip'];header=bytes.fromhex(encoded['header_hex'])
    if len(raw)!=library['size'] or digest(raw)!=library['sha256']:
        raise ValueError('Complete original raw ELF hash required before compression')
    if encoded['compresslevel']!=6 or len(header)!=10 or header[:4]!=b'\x1f\x8b\x08\x00' or header[4:9]!=b'\x00'*5:
        raise ValueError('Original fixed no-option, mtime0, level6 gzip header required')
    generated=gzip.compress(raw,compresslevel=6,mtime=0)
    if generated[:9]!=header[:9]:raise ValueError('Unexpected gzip header fields; no silent recoding')
    # Python3.12 delegates this nonsemantic OS byte to platform-specific zlib.
    generated=generated[:9]+header[9:10]+generated[10:]
    if len(generated)!=encoded['size'] or digest(generated)!=encoded['sha256']:
        raise ValueError('Reconstructed gzip must match the entire original transported blob SHA')
    return generated


def reconstruct(prefix,spec,output):
    """Use dpkg's stream only as a codec; raw/gzip full SHAs prove the output."""
    audit=checked_prefix(prefix,spec);output=Path(output)
    if not output.is_dir() or output.is_symlink():raise ValueError('Existing owned reconstruction output required')
    log=output/'decoder.stderr';process=None
    with log.open('xb') as error:
        try:
            process=subprocess.Popen(['dpkg-deb','--fsys-tarfile',str(prefix)],stdout=subprocess.PIPE,stderr=error,
                                     start_new_session=os.name!='nt')
            raw=extract_library(process.stdout,spec)
        finally:
            if process is not None:
                process.stdout.close()
                if process.poll() is None:
                    try:
                        if os.name=='nt':process.terminate()
                        else:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name=='nt':process.kill()
                    else:os.killpg(process.pid,signal.SIGKILL)
                    process.wait(timeout=5)
    encoded=canonical_gzip(raw,spec)
    for name,payload in [(spec['library']['name'],raw),(spec['gzip']['name'],encoded)]:
        with (output/name).open('xb') as stream:stream.write(payload)
    return {**audit,'raw_library_sha256':digest(raw),'canonical_gzip_sha256':digest(encoded),
            'decoder_command':'dpkg-deb --fsys-tarfile','decoder_returncode':process.returncode,
            'decoder_stopped_after_exact_selected_member':True,'complete_package_or_JIT_scope_claim':False}
