import importlib.util
import unittest
from experiments.native_int8_ffn_probe import quantize_linear,discrepancy,convert,_named_storage,run
TORCH=importlib.util.find_spec("torch") is not None

@unittest.skipUnless(TORCH,"Optional native PyTorch CPU quantization unavailable")
class NativeQuantizationTests(unittest.TestCase):
    def setUp(self):
        import torch
        if "x86" not in torch.backends.quantized.supported_engines:
            self.skipTest("x86 quantized engine unavailable")
        self.engine=torch.backends.quantized.engine
        torch.backends.quantized.engine="x86"
    def tearDown(self):
        import torch
        if hasattr(self,"engine"):
            torch.backends.quantized.engine=self.engine
    def test_actual_qint8_and_accounting(self):
        import torch
        torch.manual_seed(5)
        l=torch.nn.Linear(32,16,bias=False).eval()
        q,s=quantize_linear(l)
        self.assertEqual(q.weight().dtype,torch.qint8)
        self.assertEqual(q.weight().q_per_channel_axis(),0)
        self.assertEqual(s["weights"],32*16)
        self.assertEqual(s["fp32_before_bytes"],32*16*4)
        self.assertEqual(s["qint8_unpacked_payload_bytes"],32*16)
        self.assertEqual(s["scale_tensor_bytes"],16*8)
        self.assertEqual(s["zero_point_tensor_bytes"],16*8)
        x=torch.randn(1,2,32)
        with torch.inference_mode():
            a,b=l(x),q(x)
        self.assertEqual(tuple(a.shape),tuple(b.shape))
        self.assertTrue(torch.isfinite(b).all())
        self.assertLess(float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a)),.1)
    def test_comparison(self):
        import torch
        a=torch.arange(20.).reshape(1,1,20)
        m=discrepancy(a,a)
        self.assertEqual(m["relative_l2"],0)
        self.assertEqual(m["top10_overlap"],1)
        self.assertTrue(m["top1_equal"])
        with self.assertRaises(RuntimeError):discrepancy(a,a[...,:10])
    def test_only_ffn_projections_replaced(self):
        import torch
        nn=torch.nn
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj=nn.Linear(8,16,bias=False)
                self.up_proj=nn.Linear(8,16,bias=False)
                self.down_proj=nn.Linear(16,8,bias=False)
            def forward(self,x):
                return self.down_proj(nn.functional.silu(self.gate_proj(x))*self.up_proj(x))
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_type="linear_attention"
                self.attention=nn.Linear(8,8)
                self.mlp=MLP()
        class Stack(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers=nn.ModuleList([Layer(),Layer()])
                self.embed=nn.Embedding(32,8)
        model=Stack().eval()
        old_embed=model.embed.weight
        old_att=model.layers[0].attention
        pre=_named_storage(model)
        summary=convert(model)
        post=_named_storage(model)
        self.assertEqual(summary["converted_projections"],6)
        self.assertIs(model.embed.weight,old_embed)
        self.assertIs(model.layers[0].attention,old_att)
        self.assertEqual(pre["named_parameter_numel"]-post["named_parameter_numel"],6*8*16)
        self.assertEqual(tuple(model.layers[0].mlp(torch.ones(1,2,8)).shape),(1,2,8))

    def test_paired_warm_protocol_with_fixed_continuations(self):
        import torch
        from types import SimpleNamespace
        class FakeCached(torch.nn.Module):
            def forward(self,input_ids,attention_mask,past_key_values,use_cache,return_dict,logits_to_keep):
                prior=past_key_values if past_key_values is not None else torch.empty((1,0),dtype=torch.long)
                seq=torch.cat([prior,input_ids],dim=1)
                if seq.shape!=attention_mask.shape:raise RuntimeError("Bad cache mask")
                scores=torch.arange(20,dtype=torch.float32).reshape(1,1,20)
                scores=torch.roll(scores,int(seq.sum())%20,dims=-1)
                return SimpleNamespace(logits=scores,past_key_values=seq if use_cache else None)
        ids=[torch.tensor([[1,2]]),torch.tensor([[2,3,4]])]
        base,continuations,ms=run(FakeCached(),ids,2)
        candidate,after,cm=run(FakeCached(),ids,2,continuations)
        self.assertEqual(ms["prefill"]["samples"],4)
        self.assertEqual(cm["cached_decode"]["samples"],4)
        self.assertEqual(ms["cache_vs_fresh"]["top1_agreement"],1)
        self.assertEqual(cm["cache_vs_fresh"]["max_max_abs"],0)
        for a,b in zip(base,candidate):
            self.assertTrue(torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]))
        self.assertIs(after,continuations)

    def test_reject_bias(self):
        import torch
        with self.assertRaises(ValueError):quantize_linear(torch.nn.Linear(32,16,bias=True).eval())
if __name__=="__main__":unittest.main()
