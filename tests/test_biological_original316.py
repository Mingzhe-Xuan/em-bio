import json
from pathlib import Path
import pickle
import tempfile
import types
import unittest
from unittest.mock import Mock,patch
import numpy as np
import torch
from emfm.models.biological_fm.encoding import MODELS,EXTRA_MODELS,resolve_model_spec,validated_views
from emfm.models.pseudo_geneformer import NativePseudoGeneformer


class BiologicalOriginal316Tests(unittest.TestCase):
    def test_original_four_model_sources_and_default_configuration_unchanged(self):
        original={
            'state600m':('models/state-se600m','configs/state-se600m-assets.json'),
            'state100m':('models/state-se100m','configs/state-se100m-assets.json'),
            'geneformer-v1':('models/geneformer-v1-10m','configs/geneformer-v1-10m-assets.json'),
            'geneformer-cancer104m':('models/geneformer-cancer104m','configs/geneformer-v2-104m-cancer-assets.json')}
        self.assertEqual(MODELS,original)
        for name,spec in original.items():self.assertEqual(resolve_model_spec(name),spec)
        old=json.loads(Path('configs/deconvolution-biological-native-frozen-v1.json').read_text())
        new=json.loads(Path('configs/deconvolution-biological-native-original316-v1.json').read_text())
        self.assertEqual(set(old['models']),set(MODELS));self.assertEqual(set(new['models']),set(EXTRA_MODELS))
        self.assertEqual({k:v for k,v in old.items() if k not in ['models','scope']},
                         {k:v for k,v in new.items() if k not in ['models','scope']})

    def test_316_requires_explicit_profile_and_absolute_named_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'geneformer-v2-316m-external-v1'
            actual=resolve_model_spec('geneformer-original316',extra_model_profile='original316-v1',model_directory=path)
            self.assertEqual(actual,(str(path),'configs/geneformer-v2-316m-native-assets.json'))
            for kwargs in [{},{'model_directory':path},{'extra_model_profile':'original316-v1'},
                           {'extra_model_profile':'unknown','model_directory':path},
                           {'extra_model_profile':'original316-v1','model_directory':'models/geneformer-v2-316m-external-v1'},
                           {'extra_model_profile':'original316-v1','model_directory':path.parent/'wrong'}]:
                with self.assertRaises(ValueError):resolve_model_spec('geneformer-original316',**kwargs)
            for name in MODELS:
                with self.assertRaises(ValueError):resolve_model_spec(name,model_directory=path)
                with self.assertRaises(ValueError):resolve_model_spec(name,extra_model_profile='original316-v1',model_directory=path)

    def test_all_1152_views_and_sorted_4608_concat_reject_wrong_model_or_order(self):
        views={k:np.full((2,1152),i,dtype=np.float32) for i,k in enumerate(
            ['mean-last','mean-penultimate','cls-last','cls-penultimate'])}
        views['concatenated-native-views']=np.concatenate([views[k] for k in sorted(views)],axis=1)
        actual=validated_views(views,'geneformer-original316',2)
        self.assertEqual(actual['concatenated-native-views'].shape,(2,4608))
        with self.assertRaises(ValueError):validated_views(views,'geneformer-cancer104m',2)
        for change in ['drop','order','width']:
            bad={k:v.copy() for k,v in views.items()}
            if change=='drop':bad.pop('cls-last')
            elif change=='order':bad['concatenated-native-views']=bad['concatenated-native-views'][:,::-1]
            else:bad['mean-last']=bad['mean-last'][:,:768]
            with self.assertRaises(ValueError):validated_views(bad,'geneformer-original316',2)

    def test_native_encoder_width_and_version_are_bound_to_exact_publisher_variant(self):
        cases=[('Geneformer-V1-10M','V1',256),('Geneformer-V2-104M_CLcancer','V2',768),('Geneformer-V2-316M','V2',1152)]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);mapping=root/'dictionary.pkl';mapping.write_bytes(pickle.dumps({'A':'ENSG1'}))
            tokenizer=Mock();gf=types.SimpleNamespace(__file__=str(root/'geneformer/__init__.py'),
                TranscriptomeTokenizer=tokenizer,ENSEMBL_DICTIONARY_FILE_30M=str(mapping),ENSEMBL_DICTIONARY_FILE=str(mapping))
            for variant,version,width in cases:
                manifest=root/'assets.json';manifest.write_text(json.dumps({'variant':variant}))
                with patch.dict('sys.modules',{'geneformer':gf}),patch('torch.cuda.device_count',return_value=1),\
                     patch('emfm.data.geneformer_inputs.verify_native_install',return_value={'checked':True}),\
                     patch('emfm.models.geneformer_embedding.load_native_geneformer',return_value=(object(),{'variant':variant})):
                    encoder=NativePseudoGeneformer(root,manifest,root)
                self.assertEqual((encoder.version,encoder.width),(version,width))
                self.assertEqual(tokenizer.call_args.kwargs['model_version'],version)


if __name__=='__main__':unittest.main()
