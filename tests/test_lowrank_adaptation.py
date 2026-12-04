import io
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'Optional Torch runtime is not installed in the tiny CPU environment')
class LowRankTests(unittest.TestCase):
    def test_native_token_wrapper_preserves_gradients_and_rejects_invalid_axes(self):
        from emfm.models.state_token_adaptation import native_token_embeddings
        from torch import nn
        class NativeFixture(nn.Module):
            def __init__(self):
                super().__init__();self.pe_embedding=nn.Embedding(8,4);self.projection=nn.Linear(4,4);self.dataset_embedder=nn.Linear(4,2)
            def _compute_embedding_for_batch(self,batch):
                value=self.projection((self.pe_embedding(batch[0])*batch[7].unsqueeze(-1)).sum(dim=1))
                return None,None,None,value,value
        model=NativeFixture();ids=torch.tensor([[0,1,2],[0,3,4]]);weights=torch.tensor([[0.,.2,.8],[0.,.6,.4]]);masks=torch.zeros_like(ids,dtype=torch.bool)
        encoded=native_token_embeddings(model,ids,weights,masks);self.assertEqual(tuple(encoded.shape),(2,6))
        encoded.square().mean().backward();self.assertIsNotNone(model.projection.weight.grad);self.assertIsNotNone(model.dataset_embedder.weight.grad)
        for invalid in ((ids.float(),weights,masks),(ids,weights[:,:2],masks),(ids,weights*float('nan'),masks),(ids+8,weights,masks)):
            with self.assertRaises(ValueError):native_token_embeddings(model,*invalid)

    def test_exact_initial_native_output_frozen_base_learning_and_checkpoint_replay(self):
        from emfm.models.lowrank_adaptation import install_state_lowrank,adapter_record,restore_adapters,frozen_parameter_versions
        from torch import nn
        class Block(nn.Module):
            def __init__(self):
                super().__init__();self.qkv_proj=nn.Linear(4,12);self.out_proj=nn.Linear(4,4);self.linear1=nn.Linear(4,8);self.linear2=nn.Linear(8,4)
            def forward(self,x):return x+self.out_proj(self.qkv_proj(x)[:,:4])+self.linear2(self.linear1(x))
        class TinyState(nn.Module):
            def __init__(self):
                super().__init__();self.encoder=nn.Sequential(nn.Linear(4,4));self.transformer_encoder=nn.Module();self.transformer_encoder.layers=nn.ModuleList([Block()]);self.decoder=nn.Sequential(nn.Identity(),nn.Linear(4,3))
            def forward(self,x):return self.decoder(self.transformer_encoder.layers[0](self.encoder(x)))
        torch.manual_seed(8);model=TinyState();original={n:p.detach().clone() for n,p in model.named_parameters()};base_parameters=list(model.named_parameters())
        original_state={k:v.clone() for k,v in model.state_dict().items()};x=torch.randn(32,4);y=x@torch.randn(4,3)
        before=model(x).detach();targets=install_state_lowrank(model,2,2)
        torch.testing.assert_close(model(x),before,atol=0,rtol=0);self.assertEqual(len(targets),6)
        versions=frozen_parameter_versions(model);optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.03)
        initial=torch.mean((model(x)-y)**2).item()
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True);loss=torch.mean((model(x)-y)**2);loss.backward();optimizer.step()
        self.assertLess(torch.mean((model(x)-y)**2).item(),initial/3)
        self.assertEqual(frozen_parameter_versions(model),versions)
        for name,p in base_parameters:
            self.assertIsNone(p.grad);torch.testing.assert_close(p,original[name],atol=0,rtol=0)
        buffer=io.BytesIO();torch.save(adapter_record(model),buffer);buffer.seek(0);record=torch.load(buffer,weights_only=True)
        clone=TinyState();clone.load_state_dict(original_state,strict=True);install_state_lowrank(clone,2,2);restore_adapters(clone,record)
        torch.testing.assert_close(clone(x),model(x),atol=0,rtol=0)
        bad={**record,'weights':dict(record['weights'])};bad['weights'].pop(next(iter(bad['weights'])))
        with self.assertRaises(ValueError):restore_adapters(clone,bad)
        with self.assertRaises(ValueError):install_state_lowrank(model,2,2)
        with self.assertRaises(ValueError):install_state_lowrank(nn.Linear(4,3),2,2)
