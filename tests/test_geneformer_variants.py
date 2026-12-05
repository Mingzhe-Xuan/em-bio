import unittest
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np

from emfm.models.geneformer_embedding import native_variant_shape
from emfm.data.geneformer_embeddings import validate_embedding_axes,native_view_names


class NativeVariantTests(unittest.TestCase):
    def test_exact_publisher_shapes_and_explicit_widths(self):
        cases=(('Geneformer-V1-10M','V1',(6,256,2048,25426)),
               ('Geneformer-V2-104M_CLcancer','V2',(12,768,4096,20275)),
               ('Geneformer-V2-316M','V2',(18,1152,4096,20275)))
        axes={'sample_ids':np.asarray(['one','two']),'kinds':np.asarray(['measured','reference-pooled'])}
        for variant,version,shape in cases:
            self.assertEqual(native_variant_shape(variant),(version,shape))
            views={name:np.ones((2,shape[1]),dtype=np.float32) for name in native_view_names(version)}
            validate_embedding_axes(views,axes,version,variant)
            with self.assertRaises(ValueError):validate_embedding_axes(views,axes,'V2' if version=='V1' else 'V1',variant)
            bad={name:value[:,:-1] for name,value in views.items()}
            with self.assertRaises(ValueError):validate_embedding_axes(bad,axes,version,variant)
        views={name:np.ones((2,1152)) for name in native_view_names('V2')}
        with self.assertRaises(ValueError):validate_embedding_axes(views,axes,'V2')
        with self.assertRaises(ValueError):validate_embedding_axes(views,axes,'V2','Geneformer-V2-104M_CLcancer')
        with self.assertRaises(ValueError):native_variant_shape('unknown-316M')

    def test_316_loader_keeps_full_integrity_and_architecture_before_allocation(self):
        from emfm.models.geneformer_embedding import load_native_geneformer
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);assets=[]
            for name,payload in (('config.json',b'{}'),('model.safetensors',b'opaque-synthetic')):
                (root/name).write_bytes(payload)
                assets.append({'filename':name,'size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
            manifest={'repository':'ctheodoris/Geneformer','revision':'1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5',
                      'variant':'Geneformer-V2-316M','assets':assets}
            path=root/'assets.json';path.write_text(json.dumps(manifest))
            config=SimpleNamespace(num_hidden_layers=18,hidden_size=1152,max_position_embeddings=4096,
                                   vocab_size=20275,architectures=['BertForMaskedLM'])
            factory=Mock(return_value=SimpleNamespace(to=lambda _:None))
            transformer=SimpleNamespace(BertConfig=SimpleNamespace(from_json_file=lambda _:config),BertForMaskedLM=factory)
            with patch.dict(sys.modules,{'transformers':transformer,'safetensors.torch':SimpleNamespace(load_file=lambda *a,**k:{})}), \
                 patch('emfm.models.geneformer_embedding.strict_load_publisher_tensors',return_value={'all_serialized_tensors_retained_exactly':True}):
                _,loading=load_native_geneformer(root,path,device='cpu')
                self.assertEqual(loading['variant'],'Geneformer-V2-316M');self.assertEqual(loading['last_hidden_layer'],18)
                factory.assert_called_once_with(config);factory.reset_mock()
                config.hidden_size=768
                with self.assertRaisesRegex(ValueError,'architecture'):load_native_geneformer(root,path,device='cpu')
                factory.assert_not_called();config.hidden_size=1152
                (root/'model.safetensors').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'integrity'):load_native_geneformer(root,path,device='cpu')
                factory.assert_not_called()


if __name__=='__main__':unittest.main()
