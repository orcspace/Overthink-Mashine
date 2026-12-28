import importlib.util
import unittest
from experiments.weight_only_ffn_probe import reconstruct_linear,reconstruct_model
from experiments.native_int8_ffn_probe import quantize_linear
TORCH=importlib.util.find_spec("torch") is not None

@unittest.skipUnless(TORCH,"Optional native PyTorch unavailable")
class FixedWeightsTests(unittest.TestCase):
    def setUp(self):
        import torch
        if "x86" not in torch.backends.quantized.supported_engines:self.skipTest("x86 engine unavailable")
        self.engine=torch.backends.quantized.engine;torch.backends.quantized.engine="x86"
    def tearDown(self):
        import torch
        if hasattr(self,"engine"):torch.backends.quantized.engine=self.engine
    def test_exact_same_quantizer_reconstruction(self):
        import torch
        torch.manual_seed(8)
        layer=torch.nn.Linear(32,16,bias=False).eval()
        original=layer.weight.detach().clone();ptr=layer.weight.data_ptr()
        packed,_=quantize_linear(layer)
        expected=packed.weight().dequantize()
        report=reconstruct_linear(layer)
        self.assertEqual(layer.weight.dtype,torch.float32)
        self.assertEqual(layer.weight.data_ptr(),ptr)
        self.assertTrue(torch.equal(layer.weight,expected))
        self.assertGreater(report["relative_weight_l2"],0)
        self.assertLess(report["relative_weight_l2"],.03)
        x=torch.randn(1,3,32)
        with torch.no_grad():
            self.assertTrue(torch.equal(layer(x),torch.nn.functional.linear(x,expected)))
            self.assertFalse(torch.equal(layer(x),torch.nn.functional.linear(x,original)))
    def test_native_identity_unchanged(self):
        import torch
        nn=torch.nn
        class MLP(nn.Module):
            def __init__(self):
                super().__init__();self.gate_proj=nn.Linear(8,16,bias=False);self.up_proj=nn.Linear(8,16,bias=False);self.down_proj=nn.Linear(16,8,bias=False)
        class Layer(nn.Module):
            def __init__(self):
                super().__init__();self.layer_type="full_attention";self.attention=nn.Linear(8,8);self.mlp=MLP()
        class Model(nn.Module):
            def __init__(self):
                super().__init__();self.layers=nn.ModuleList([Layer()])
        model=Model().eval();old=model.layers[0].attention.weight.detach().clone()
        old_mlp=model.layers[0].mlp
        report=reconstruct_model(model)
        self.assertEqual(report["reconstructed_projections"],3)
        self.assertEqual(report["reconstructed_weights"],3*8*16)
        self.assertIs(model.layers[0].mlp,old_mlp)
        self.assertTrue(torch.equal(model.layers[0].attention.weight,old))

if __name__=="__main__":unittest.main()
