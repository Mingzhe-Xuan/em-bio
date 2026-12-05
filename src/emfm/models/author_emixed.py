"""Run the checksum-pinned author R RNA core; keep paper corrections explicit."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
import zipfile
import numpy as np
from emfm.data.download import sha256_file

REVISION='739456c597ca6a2902e295ed7e7ad4283d1ce03a'


def verified_emixed_core(archive_directory,manifest_path,*,prefer_transport=True):
    spec=json.loads(Path(manifest_path).read_text());name=spec['archive_filename']
    if (spec['repository']!='manqicai/EMixed' or spec['revision']!=REVISION
            or Path(name).name!=name or spec['archive_prefix']!='EMixed-'+REVISION+'/'):
        raise ValueError('Exact pinned EMixed author source required')
    bundle=spec.get('source_bundle');use_bundle=False
    if prefer_transport and bundle:
        if bundle['filename']!='emixed-'+REVISION+'-core-only-v1.zip' or bundle['member']!='EM_algo.R':
            raise ValueError('Exact safe EMixed core transport names required')
        candidate=Path(archive_directory)/bundle['filename']
        use_bundle=candidate.exists() or candidate.is_symlink()
    actual=bundle if use_bundle else {'filename':name,'size':spec['archive_size'],'sha256':spec['archive_sha256']}
    archive=Path(archive_directory)/actual['filename']
    if archive.is_symlink() or archive.stat().st_size!=actual['size'] or sha256_file(archive)!=actual['sha256']:
        raise ValueError('Complete EMixed source archive integrity required')
    entries=[r for r in spec['files'] if r['path']=='R/EM_algo.R']
    if len(entries)!=1:raise ValueError('One exact original author EM core required')
    member=bundle['member'] if use_bundle else spec['archive_prefix']+'R/EM_algo.R'
    with zipfile.ZipFile(archive) as z:
        if z.namelist().count(member)!=1:raise ValueError('Unique original author EM core member required')
        if use_bundle and z.namelist()!=[member]:raise ValueError('Exact single core transport member required')
        payload=z.read(member)
    record=entries[0]
    if len(payload)!=record['size'] or hashlib.sha256(payload).hexdigest()!=record['sha256']:
        raise ValueError('Exact original EMixed R source bytes required')
    if use_bundle and (bundle['derived_from_full_publisher_archive_sha256']!=spec['archive_sha256']
                       or bundle['unmodified_core_sha256']!=record['sha256']):
        raise ValueError('Exact original EMixed R source provenance required')
    return payload,{'repository':spec['repository'],'revision':REVISION,'archive_sha256':actual['sha256'],
                    'integrity_archive':actual['filename'],'integrity_archive_kind':'core-only-transport' if use_bundle else 'publisher-full',
                    'publisher_archive_sha256':spec['archive_sha256'],'publisher_full_archive_verified_this_load':not use_bundle,
                    'core_sha256':record['sha256'],'core_executed_without_edits':True,
                    'scope':'Author base-R EM_deconv omega0; neutral DNAm compatibility arrays, not measured DNAm or full EMixed package/QN'}


def make_emixed_core_transport(archive_directory,manifest_path,output_directory):
    payload,record=verified_emixed_core(archive_directory,manifest_path,prefer_transport=False)
    info=zipfile.ZipInfo('EM_algo.R',date_time=(2000,1,1,0,0,0));info.create_system=3
    info.compress_type=zipfile.ZIP_STORED;info.external_attr=0o100600<<16
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w') as z:z.writestr(info,payload)
    content=buffer.getvalue();target=Path(output_directory)/('emixed-'+REVISION+'-core-only-v1.zip')
    if target.is_symlink():raise ValueError('Core transport target must not be a link')
    if target.exists():
        if target.read_bytes()!=content:raise ValueError('Existing core transport must not be overwritten')
    else:
        with target.open('xb') as f:f.write(content)
    return {'filename':target.name,'size':len(content),'sha256':hashlib.sha256(content).hexdigest(),'member':'EM_algo.R',
            'derived_from_full_publisher_archive_sha256':record['publisher_archive_sha256'],
            'unmodified_core_sha256':record['core_sha256']}


def author_emixed_rna(counts,profiles,archive_directory,rscript,manifest_path='configs/emixed-source-v1.json',
                      iterations=500,stopping=1e-4,cell_sizes=None,neutral_dna_beta=.5,timeout=3600,scratch_directory=None):
    x=np.asarray(counts,dtype=float);phi=np.asarray(profiles,dtype=float)
    if (x.ndim!=2 or phi.ndim!=2 or min(x.shape)<1 or phi.shape[1]<2 or x.shape[1]!=phi.shape[0]
            or not np.isfinite(x).all() or not np.isfinite(phi).all() or np.any(x<0) or np.any(phi<0)
            or np.any(x.sum(axis=1)<=0) or not np.allclose(phi.sum(axis=0),1,atol=1e-12,rtol=0)
            or np.any((phi.sum(axis=1)==0)&(x.sum(axis=0)>0)) or type(iterations) is not int or iterations<1
            or not np.isfinite(stopping) or stopping<=0 or not 0<neutral_dna_beta<1):
        raise ValueError('Finite nonnegative RNA counts, normalized complete profiles and positive solver settings required')
    sizes=np.ones(phi.shape[1]) if cell_sizes is None else np.asarray(cell_sizes,dtype=float)
    if sizes.shape!=(phi.shape[1],) or not np.isfinite(sizes).all() or np.any(sizes<=0):
        raise ValueError('Positive explicitly ordered cell sizes required')
    payload,source=verified_emixed_core(archive_directory,manifest_path)
    runner=Path(__file__).resolve().parents[3]/'scripts'/'emixed_rna_core.R'
    started=perf_counter();env=dict(os.environ);env['LC_ALL']='C'
    with tempfile.TemporaryDirectory(prefix='emixed-core-',dir=scratch_directory) as directory:
        folder=Path(directory);core=folder/'EM_algo.R';core.write_bytes(payload)
        for name,array in [('counts',x),('profiles',phi),('cell_sizes',sizes.reshape(1,-1))]:
            np.savetxt(folder/(name+'.tsv'),array,fmt='%.17g',delimiter='\t')
        command=[str(rscript),'--vanilla',str(runner),str(core),str(folder/'counts.tsv'),str(folder/'profiles.tsv'),
                 str(folder/'cell_sizes.tsv'),str(folder/'output.tsv'),str(iterations),str(stopping),str(neutral_dna_beta)]
        result=subprocess.run(command,capture_output=True,text=True,timeout=timeout,env=env)
        if result.returncode:raise RuntimeError('Author R core failed: '+result.stderr[-2000:])
        q=np.loadtxt(folder/'output.tsv',delimiter='\t',ndmin=2)
    if q.shape!=(len(x),phi.shape[1]) or not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(axis=1),1,atol=1e-10,rtol=0):
        raise ValueError('Complete finite normalized original R output required')
    corrected=q/sizes;corrected/=corrected.sum(axis=1,keepdims=True)
    return {'native_read_fractions':q,'paper_cell_size_corrected_fractions':corrected,'source':source,
            'native_iterations_limit':iterations,'native_stopping_frobenius':stopping,
            'cell_sizes_forwarded_to_original_core':sizes,'paper_cell_size_correction_applied_externally':True,
            'r_stdout':result.stdout.strip(),'seconds_including_process':perf_counter()-started}
