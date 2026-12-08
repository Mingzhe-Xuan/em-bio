import copy,gzip,hashlib,io,json,os,subprocess,sys,tarfile,tempfile,unittest
from pathlib import Path
from emfm.infrastructure.driver_assets.resources import derive,validate_assets,install_assets,selected_names,digest,ar_members,derivation_directory_mode
from emfm.infrastructure.external_baselines.driver import private_driver_environment


def tar_bytes(rows):
    output=io.BytesIO()
    with tarfile.open(fileobj=output,mode='w:gz') as tar:
        for name,data,kind in rows:
            m=tarfile.TarInfo(name);m.size=len(data) if kind==tarfile.REGTYPE else 0;m.type=kind
            if kind==tarfile.SYMTYPE:m.linkname='/outside/task'
            tar.addfile(m,io.BytesIO(data) if kind==tarfile.REGTYPE else None)
    return output.getvalue()


def fixture(root,transform=None,identity=None):
    spec={'package':'libnvidia-compute-580','package_version':'580.178.04-test','kernel_driver':'580.178.04'}
    data=b'\x7fELF\x02\x01'+b'\0'*12+(62).to_bytes(2,'little')+b'\0'*44+b'tiny opaque resource fixture'
    rows=[('./usr/lib/x86_64-linux-gnu/'+n,data,tarfile.REGTYPE) for n in selected_names(spec['kernel_driver'])]
    if transform:rows=transform(rows)
    control=identity or 'Package: libnvidia-compute-580\nVersion: 580.178.04-test\nArchitecture: amd64\n'
    members=[('debian-binary',b'2.0\n'),('control.tar.gz',tar_bytes([('./control',control.encode(),tarfile.REGTYPE)])),('data.tar.gz',tar_bytes(rows))]
    package=b'!<arch>\n'
    for name,b in members:
        header=(name+'/').ljust(16)+'0'.ljust(12)+'0'.ljust(6)+'0'.ljust(6)+'100644'.ljust(8)+str(len(b)).ljust(10)+'`\n'
        assert len(header)==60
        package+=header.encode()+b+(b'\n' if len(b)%2 else b'')
    path=root/'official.deb';path.write_bytes(package);spec.update(size=len(package),sha256=digest(package))
    return path,spec


class DriverAssetsTests(unittest.TestCase):
    def test_local_windows_inherits_acl_linux_stays_private(self):
        self.assertEqual(derivation_directory_mode('nt'),0o777)
        self.assertEqual(derivation_directory_mode('posix'),0o700)

    def test_parent_and_complete_asset_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package,spec=fixture(root);out=root/'assets'
            m=derive(package,out,spec);raw=validate_assets(out,m,spec)
            self.assertEqual(set(raw),set(selected_names(spec['kernel_driver'])))
            self.assertFalse(m['child_hashes_independently_published']);self.assertFalse(m['jit_compiler_libraries_included'])
            self.assertTrue(m['whole_parent_publisher_hash_verified_before_derivation'])
            self.assertEqual(json.loads((out/'asset-manifest.json').read_text()),m)
            with self.assertRaises(FileExistsError):derive(package,out,spec)

    def test_parent_sha_and_control_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package,spec=fixture(root)
            wrong={**spec,'sha256':'0'*64}
            with self.assertRaises(ValueError):derive(package,root/'bad',wrong)
            self.assertFalse((root/'bad').exists())
            package,spec=fixture(root,identity='Package: unrelated\nVersion: 580.178.04-test\nArchitecture: amd64\n')
            with self.assertRaises(ValueError):derive(package,root/'wrong-control',spec)

    def test_truncated_ar_is_never_adopted(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package,spec=fixture(root);broken=package.read_bytes()[:-17];package.write_bytes(broken)
            spec.update(size=len(broken),sha256=digest(broken))
            with self.assertRaises(ValueError):ar_members(package,spec)

    def test_missing_duplicate_unsafe_or_nonregular_members(self):
        transformations=[lambda rows:rows[1:],lambda rows:rows+[rows[0]],
            lambda rows:[('../'+rows[0][0],rows[0][1],tarfile.REGTYPE),*rows[1:]],
            lambda rows:[(rows[0][0],b'',tarfile.SYMTYPE),*rows[1:]],
            lambda rows:[(rows[0][0],b'not ELF',tarfile.REGTYPE),*rows[1:]]]
        for change in transformations:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);package,spec=fixture(root,change)
                with self.assertRaises(ValueError):derive(package,root/'assets',spec)
                self.assertFalse((root/'assets').exists())

    def test_compressed_corruption_and_false_expanded_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package,spec=fixture(root);out=root/'assets';m=derive(package,out,spec)
            name=next(iter(m['files']));p=out/m['files'][name]['compressed_file'];original=p.read_bytes()
            p.write_bytes(original[:-1]+bytes([original[-1]^1]))
            with self.assertRaises(ValueError):validate_assets(out,m,spec)
            p.write_bytes(original);bad=copy.deepcopy(m);bad['files'][name]['sha256']='0'*64
            with self.assertRaises(ValueError):validate_assets(out,bad,spec)
            bad=copy.deepcopy(m);bad['files'][name]['size']-=1
            with self.assertRaises(ValueError):validate_assets(out,bad,spec)

    def test_manifest_scope_paths_and_parent_pin(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package,spec=fixture(root);out=root/'assets';m=derive(package,out,spec)
            changes=[lambda x:x['parent'].update(sha256='0'*64),lambda x:x.update(child_hashes_independently_published=True),
                lambda x:x.update(jit_compiler_libraries_included=True),lambda x:x['files'].pop(next(iter(x['files']))),
                lambda x:x['files'][next(iter(x['files']))].update(compressed_file='../outside')]
            for change in changes:
                bad=copy.deepcopy(m);change(bad)
                with self.assertRaises(ValueError):validate_assets(out,bad,spec)

    @unittest.skipIf(os.name=='nt','Windows symlink creation requires separate OS privilege; Linux validation is Slurm')
    def test_exclusive_private_library_aliases_and_ready_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package,spec=fixture(root);out=root/'assets';m=derive(package,out,spec)
            target=root/'env';library=target/'runtime/usr/lib/x86_64-linux-gnu';install_assets(out,m,library,spec)
            for stem in ['libcuda','libnvidia-ml']:
                alias=library/(stem+'.so.1');self.assertTrue(alias.is_symlink());self.assertTrue(alias.resolve().is_relative_to(target))
                self.assertFalse(os.path.isabs(os.readlink(alias)))
            with self.assertRaises(FileExistsError):install_assets(out,m,library,spec)
            ready={'kernel_driver':spec['kernel_driver'],'cuda_matrix_test_passed':True,'libraries':{
                name:{'size':len(value),'sha256':digest(value)} for name,value in validate_assets(out,m,spec).items()}}
            (target/'native-driver-ready.json').write_text(json.dumps(ready))
            env=private_driver_environment({'LD_LIBRARY_PATH':'original'},target,' driver 580.178.04 kernel ',allowed_root=root)
            self.assertTrue(env['LD_LIBRARY_PATH'].startswith(str(library)))
            with self.assertRaises(ValueError):private_driver_environment({},target,' driver 580.196.07 kernel ',allowed_root=root)

    def test_validation_slurm_guard(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        cmd=[sys.executable,'scripts/driver_assets/validate.py']
        for key in ['asset-root','storage-root','manifest-sha256','expected-source','run-id']:cmd+=['--'+key,'x']
        p=subprocess.run(cmd,capture_output=True,text=True,env=env);self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr)


if __name__=='__main__':unittest.main()
