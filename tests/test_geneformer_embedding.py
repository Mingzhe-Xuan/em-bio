import copy
import sys
import types
import unittest
from unittest.mock import patch
try:
    import torch
    from transformers import BertConfig,BertForMaskedLM
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'Optional Torch/Transformers runtime absent')
class StrictGeneformerTests(unittest.TestCase):
    def model(self):
        return BertForMaskedLM(BertConfig(vocab_size=17,hidden_size=8,intermediate_size=12,num_hidden_layers=2,
            num_attention_heads=2,max_position_embeddings=12,hidden_dropout_prob=0,attention_probs_dropout_prob=0,output_hidden_states=True))

    def test_actual_tied_aliases_and_old_publisher_position_buffer_preserved_exactly(self):
        from emfm.models.geneformer_embedding import strict_load_publisher_tensors
        torch.manual_seed(4);original=self.model();weights={k:v.clone() for k,v in original.state_dict().items()}
        for name in ('cls.predictions.decoder.weight','cls.predictions.decoder.bias'):weights.pop(name)
        weights['bert.embeddings.position_ids']=original.bert.embeddings.position_ids.clone()
        target=self.model();record=strict_load_publisher_tensors(target,weights)
        self.assertTrue(record['strict_state_dict_loaded']);self.assertEqual(len(record['restored_actual_tied_aliases']),2)
        self.assertEqual(record['preserved_publisher_buffers'],['bert.embeddings.position_ids'])
        self.assertTrue(all(not p.requires_grad for p in target.parameters()))
        original.eval();x=torch.tensor([[1,3,4,2]])
        with torch.no_grad():torch.testing.assert_close(original(x).logits,target(x).logits,atol=0,rtol=0)

    def test_nonalias_missing_extra_shape_conflicting_alias_and_non_native_buffer_rejected(self):
        from emfm.models.geneformer_embedding import strict_load_publisher_tensors
        model=self.model();valid={k:v.clone() for k,v in model.state_dict().items()}
        for fault in ('missing','extra','shape','alias','buffer','nonfinite'):
            with self.subTest(fault=fault):
                weights=copy.deepcopy(valid)
                if fault=='missing':weights.pop('bert.encoder.layer.0.attention.self.query.weight')
                if fault=='extra':weights['unknown.weight']=torch.ones(1)
                if fault=='shape':weights['cls.predictions.transform.dense.weight']=torch.ones(2,3)
                if fault=='alias':weights['cls.predictions.decoder.weight'][0,0]+=1
                if fault=='buffer':weights['bert.embeddings.position_ids']=torch.zeros_like(model.bert.embeddings.position_ids)
                if fault=='nonfinite':weights['cls.predictions.bias'][0]=float('nan')
                with self.assertRaises(ValueError):strict_load_publisher_tensors(self.model(),weights)

    def test_native_extractor_uses_actual_final_layer_modes_and_source_order(self):
        from emfm.models.geneformer_embedding import extract_native_geneformer
        records=[]
        def native(model,dataset,**kwargs):
            records.append(kwargs);model(input_ids=torch.ones((len(dataset),2),dtype=torch.long),attention_mask=torch.ones((len(dataset),2),dtype=torch.long))
            return torch.arange(len(dataset)*8).reshape(len(dataset),8).float()
        class Rows(list):
            def select(self,rows):return Rows(self[r] for r in rows)
        module=types.SimpleNamespace(get_embs=native)
        for version,size,special,modes in [('V1',2048,False,['cell']),('V2',4096,True,['cell','cls'])]:
            records.clear();model=self.model().eval();model.config.max_position_embeddings=size
            tokenizer=types.SimpleNamespace(model_input_size=size,special_token=special,gene_token_dict={'<pad>':0,'ENSG1':3})
            with patch.dict(sys.modules,{'geneformer':types.ModuleType('geneformer'),'geneformer.emb_extractor':module}):
                result=extract_native_geneformer(model,Rows(['sample-b','sample-a']),tokenizer,version)
            self.assertEqual([r['emb_mode'] for r in records],modes);self.assertTrue(all(r['layer_to_quant']==2 for r in records))
            self.assertEqual(result['mean-last'].shape,(2,8));self.assertEqual(result['mean-last'][1,0],8)

    def test_two_layers_and_poolings_share_one_forward_without_reusing_changed_inputs(self):
        from emfm.models.geneformer_embedding import extract_native_geneformer,_SingleNativeBatch
        class Rows(list):
            def select(self,rows):return Rows(self[r] for r in rows)
        calls=[];model=self.model().eval();model.config.max_position_embeddings=4096
        hook=model.bert.register_forward_hook(lambda *args:calls.append(1))
        def native(model,dataset,**kwargs):
            ids=torch.tensor([[int(i),2] for i in dataset]);output=model(input_ids=ids,attention_mask=torch.ones_like(ids))
            values=output.hidden_states[kwargs['layer_to_quant']]
            return values.mean(dim=1) if kwargs['emb_mode']=='cell' else values[:,0]
        tokenizer=types.SimpleNamespace(model_input_size=4096,special_token=True,gene_token_dict={'<pad>':0,'ENSG1':3})
        with patch.dict(sys.modules,{'geneformer':types.ModuleType('geneformer'),'geneformer.emb_extractor':types.SimpleNamespace(get_embs=native)}):
            result=extract_native_geneformer(model,Rows([3,4,5]),tokenizer,'V2',batch_size=2,layer_offsets=(0,-1))
        self.assertEqual(len(calls),2);self.assertEqual(set(result),{'mean-last','cls-last','mean-penultimate','cls-penultimate'})
        with torch.no_grad():
            reference=model(input_ids=torch.tensor([[3,2],[4,2],[5,2]]),attention_mask=torch.ones((3,2),dtype=torch.long))
        torch.testing.assert_close(torch.from_numpy(result['mean-penultimate']),reference.hidden_states[1].mean(dim=1),atol=1e-6,rtol=1e-6)
        cache=_SingleNativeBatch(model);cache(input_ids=torch.tensor([[3,2]]))
        with self.assertRaisesRegex(ValueError,'same batch'):cache(input_ids=torch.tensor([[4,2]]))
        hook.remove()
