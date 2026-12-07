import hashlib,json,tempfile,unittest
from pathlib import Path
from emfm.infrastructure.external_baselines.driver import private_driver_environment,native_cuda_maps


class PrivateDriverTest(unittest.TestCase):
    def test_native_driver_mapping_does_not_confuse_bundled_cuda_runtime(self):
        text='aa-bb r-xp 0 0 1 /private/libcuda.so.580.178.04\ncc-dd r-xp 0 0 2 /torch/libcudart.so.12\nee-ff r-xp 0 0 3 /torch/libcublas.so.12\n'
        self.assertEqual(native_cuda_maps(text),text.splitlines()[:1])
    def test_optional_environment_only_and_exact_kernel_and_sha(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);target=root/'driver';library=target/'runtime/usr/lib/x86_64-linux-gnu';library.mkdir(parents=True)
            lib=library/'libcuda.so.native';lib.write_bytes(b'native')
            record={'kernel_driver':'580.178.04','cuda_matrix_test_passed':True,'libraries':{lib.name:{'size':6,'sha256':hashlib.sha256(b'native').hexdigest()}}}
            (target/'native-driver-ready.json').write_text(json.dumps(record))
            original={'LD_LIBRARY_PATH':'other','KEEP':'yes'}
            answer=private_driver_environment(original,target,'NVIDIA 580.178.04 Release',allowed_root=root)
            self.assertEqual(original['LD_LIBRARY_PATH'],'other');self.assertEqual(answer['LD_LIBRARY_PATH'],str(library)+':other')
            with self.assertRaises(ValueError):private_driver_environment(original,target,'NVIDIA 580.196.07 Release',allowed_root=root)
            lib.write_bytes(b'tamper')
            with self.assertRaises(ValueError):private_driver_environment(original,target,'NVIDIA 580.178.04 Release',allowed_root=root)


if __name__=='__main__':unittest.main()
