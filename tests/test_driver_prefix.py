from copy import deepcopy
import gzip,hashlib,io,json,os,shutil,subprocess,sys,tarfile,tempfile,unittest
from pathlib import Path
from unittest import mock

from emfm.infrastructure.driver_assets.prefix import checked_prefix,extract_library,canonical_gzip,reconstruct


def sha(data):return hashlib.sha256(data).hexdigest()


def tar_bytes(entries):
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w',format=tarfile.USTAR_FORMAT) as archive:
        for name,data in entries:
            info=tarfile.TarInfo(name);info.size=len(data);archive.addfile(info,io.BytesIO(data))
    return out.getvalue()


def ar_member(name,data):
    header=(f'{name+"/":<16}{0:<12}{0:<6}{0:<6}{0o100644:<8o}{len(data):<10}'+'`\n').encode()
    assert len(header)==60
    return header+data+(b'\n' if len(data)%2 else b'')


def fixture(root):
    name='libcuda.so.580.178.04';member='usr/lib/x86_64-linux-gnu/'+name
    raw=bytearray(8192);raw[:6]=b'\x7fELF\x02\x01';raw[18:20]=(62).to_bytes(2,'little')
    raw[64:]=b'A'*(len(raw)-64);raw=bytes(raw)
    import random
    stream=tar_bytes([('etc/OpenCL/vendors/nvidia.icd',b'libnvidia-opencl.so.1\n'),(member,raw),
                      ('later-unused-content',random.Random(7).randbytes(128*2**10))])
    with tarfile.open(fileobj=io.BytesIO(stream),mode='r:') as t:info=t.getmember(member)
    encoded=gzip.compress(raw,compresslevel=6,mtime=0);encoded=encoded[:9]+b'\x0a'+encoded[10:]
    control=tar_bytes([('control',b'Package: libnvidia-compute-580\nVersion: 580.178.04-0ubuntu0.22.04.1\nArchitecture: amd64\nMaintainer: Test <test@example.invalid>\nDescription: artificial codec fixture\n')])
    first=b'!<arch>\n'+ar_member('debian-binary',b'2.0\n')+ar_member('control.tar.gz',gzip.compress(control,mtime=0))
    compressed=gzip.compress(stream,mtime=0);whole=first+ar_member('data.tar.gz',compressed)
    prefix=whole[:-1000];p=root/'canonical-prefix.part';p.write_bytes(prefix)
    spec={'schema_version':1,'parent':{'size':len(whole),'sha256':sha(whole),'kernel_driver':'580.178.04'},
          'prefix':{'size':len(prefix),'sha256':sha(prefix)},
          'data_member':{'name':'data.tar.gz','offset':len(first)+60,'declared_size':len(compressed)},
          'library':{'member':member,'name':name,'size':len(raw),'sha256':sha(raw),'tar_offset':info.offset,'tar_data_offset':info.offset_data},
          'gzip':{'name':name+'.gz','size':len(encoded),'sha256':sha(encoded),'compresslevel':6,'header_hex':encoded[:10].hex()}}
    return p,spec,raw,stream,encoded


class DriverPrefixTests(unittest.TestCase):
    def test_separate_prefix_proof_never_claims_whole_package(self):
        with tempfile.TemporaryDirectory() as d:
            p,spec,raw,stream,encoded=fixture(Path(d));audit=checked_prefix(p,spec)
            self.assertTrue(audit['canonical_prefix_verified']);self.assertFalse(audit['complete_parent_package_verified_here'])
            self.assertLess(spec['prefix']['size'],spec['parent']['size'])
            self.assertEqual(extract_library(io.BytesIO(stream),spec),raw)

    def test_corrupted_prefix_fails_before_decoder_or_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,spec,*_=fixture(root);p.write_bytes(p.read_bytes()[:-1]+b'X')
            with mock.patch('emfm.infrastructure.driver_assets.prefix.subprocess.Popen') as launch:
                with self.assertRaisesRegex(ValueError,'prefix SHA'):reconstruct(p,spec,root)
                launch.assert_not_called()

    def test_prefix_data_member_extent_headers_fail(self):
        with tempfile.TemporaryDirectory() as d:
            p,spec,*_=fixture(Path(d))
            for key,value in [('offset',spec['data_member']['offset']+2),('declared_size',1),('name','data.tar.zst')]:
                bad=deepcopy(spec);bad['data_member'][key]=value
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,'extent'):checked_prefix(p,bad)

    def test_wrong_raw_hash_offset_and_truncated_member_fail(self):
        with tempfile.TemporaryDirectory() as d:
            p,spec,raw,stream,_=fixture(Path(d))
            bad=deepcopy(spec);bad['library']['sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'ELF SHA'):extract_library(io.BytesIO(stream),bad)
            bad=deepcopy(spec);bad['library']['tar_offset']+=512;bad['library']['tar_data_offset']+=512
            with self.assertRaisesRegex(ValueError,'offsets'):extract_library(io.BytesIO(stream),bad)
            cut=stream[:spec['library']['tar_data_offset']+len(raw)-1]
            with self.assertRaises(ValueError):extract_library(io.BytesIO(cut),spec)

    def test_symlink_tar_member_is_never_read_as_a_library(self):
        with tempfile.TemporaryDirectory() as d:
            p,spec,*_=fixture(Path(d));out=io.BytesIO()
            with tarfile.open(fileobj=out,mode='w',format=tarfile.USTAR_FORMAT) as t:
                entry=tarfile.TarInfo(spec['library']['member']);entry.type=tarfile.SYMTYPE;entry.linkname='/etc/passwd';t.addfile(entry)
            with self.assertRaisesRegex(ValueError,'regular ELF'):extract_library(io.BytesIO(out.getvalue()),spec)

    def test_size_bounds_precede_stream_reads_and_whole_package_is_not_a_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            p,spec,*_=fixture(Path(d));bad=deepcopy(spec);bad['library']['size']=129*2**20
            with self.assertRaisesRegex(ValueError,'Bounded'):checked_prefix(p,bad)
            with self.assertRaisesRegex(ValueError,'Bounded'):extract_library(io.BytesIO(b''),bad)
            bad=deepcopy(spec);bad['parent']['size']=bad['prefix']['size']
            with self.assertRaisesRegex(ValueError,'Bounded'):checked_prefix(p,bad)

    def test_platform_gzip_os_byte_normalized_to_entire_original_blob(self):
        with tempfile.TemporaryDirectory() as d:
            p,spec,raw,stream,encoded=fixture(Path(d))
            actual=canonical_gzip(raw,spec);self.assertEqual(actual,encoded);self.assertEqual(gzip.decompress(actual),raw)
            self.assertEqual(actual[9],10)

    def test_no_silent_rehash_when_gzip_or_raw_differs(self):
        with tempfile.TemporaryDirectory() as d:
            p,spec,raw,*_=fixture(Path(d));bad=deepcopy(spec);bad['gzip']['sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'entire original'):canonical_gzip(raw,bad)
            bad=deepcopy(spec);bad['gzip']['header_hex']='1f8b080001000000000a'
            with self.assertRaisesRegex(ValueError,'fixed'):canonical_gzip(raw,bad)
            with self.assertRaisesRegex(ValueError,'raw ELF'):canonical_gzip(raw[:-1]+b'B',spec)

    def test_mock_decoder_pipeline_exact_bytes_and_existing_outputs_retained(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,spec,raw,stream,encoded=fixture(root);output=root/'output';output.mkdir()
            process=mock.Mock();process.stdout=io.BytesIO(stream);process.poll.return_value=0;process.wait.return_value=0;process.returncode=0
            with mock.patch('emfm.infrastructure.driver_assets.prefix.subprocess.Popen',return_value=process):audit=reconstruct(p,spec,output)
            self.assertFalse(audit['complete_parent_package_verified_here'])
            self.assertEqual((output/spec['library']['name']).read_bytes(),raw)
            self.assertEqual((output/spec['gzip']['name']).read_bytes(),encoded)
            with mock.patch('emfm.infrastructure.driver_assets.prefix.subprocess.Popen') as launch:
                with self.assertRaises(FileExistsError):reconstruct(p,spec,output)
                launch.assert_not_called()

    @unittest.skipUnless(shutil.which('dpkg-deb'),'Native Linux dpkg prefix streaming requires allocated Linux check')
    def test_real_dpkg_truncated_package_prefix_recovers_exact_complete_member(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,spec,raw,stream,encoded=fixture(root);out=root/'native';out.mkdir()
            audit=reconstruct(p,spec,out)
            self.assertEqual((out/spec['library']['name']).read_bytes(),raw)
            self.assertEqual((out/spec['gzip']['name']).read_bytes(),encoded)
            self.assertFalse(audit['complete_package_or_JIT_scope_claim'])

    @unittest.skipIf(os.name=='nt','Actual Linux source symlink policy checked before real reconstruction')
    def test_source_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p,spec,*_=fixture(root);link=root/'link';link.symlink_to(p)
            with self.assertRaisesRegex(ValueError,'Bounded'):checked_prefix(link,spec)

    def test_real_cli_requires_slurm_before_any_resource_read(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        r=subprocess.run([sys.executable,'scripts/driver_assets/reconstruct_from_prefix.py','--prefix','absent','--asset-root','absent',
            '--storage-root','absent','--expected-source','x','--run-id','tiny'],env=env,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)


if __name__=='__main__':unittest.main()
