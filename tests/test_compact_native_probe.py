"""Synthetic validation of the optional native Compact calibration, no checkpoint."""
import importlib.util
import unittest
import numpy as np

from experiments import compact_native_probe as probe


class CompactNativeCalibrationTests(unittest.TestCase):
    def test_source_fingerprint_only_known_inputs(self):
        import tempfile,hashlib
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"model.safetensors").write_bytes(b"weights")
            (root/"config.json").write_text("{}")
            (root/"tokenizer.json").write_text("{}")
            (root/"private.txt").write_text("irrelevant")
            found=probe.source_fingerprint(root)
            self.assertEqual([x["name"] for x in found],["config.json","model.safetensors","tokenizer.json"])
            self.assertEqual(found[1]["sha256"],hashlib.sha256(b"weights").hexdigest())
            self.assertNotIn(directory,str(found))

    def test_dev_selection_uses_declared_candidates(self):
        rng=np.random.default_rng(81)
        down=rng.normal(size=(5,16)).astype(np.float32)
        train=rng.normal(size=(24,16)).astype(np.float32)
        dev=rng.normal(size=(12,16)).astype(np.float32)
        selected,base,refit,report=probe.calibrate_layer(
            down,(train,train@down.T),(dev,dev@down.T),12)
        self.assertEqual(base.shape,(5,12))
        self.assertEqual(refit.shape,(5,12))
        self.assertEqual(len(selected),12)
        self.assertEqual(len(set(selected)),len(selected))
        self.assertIn(report["choice"],(None,.1,1.))
        primary=min(report["development_candidates"],key=lambda v:v["development"]["mean"])
        self.assertEqual(report["choice"],primary["lambda"])
        np.testing.assert_array_equal(base,down[:,selected])


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"Optional PyTorch required")
class CompactNativeRuntimeTests(unittest.TestCase):
    def fake_mlp(self):
        import torch
        from torch import nn
        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.intermediate_size=16
                self.act_fn=torch.nn.functional.silu
                self.gate_proj=nn.Linear(5,16,bias=False)
                self.up_proj=nn.Linear(5,16,bias=False)
                self.down_proj=nn.Linear(16,5,bias=False)
            def forward(self,x):
                return self.down_proj(torch.nn.functional.silu(self.gate_proj(x))*self.up_proj(x))
        return MLP().eval()

    def test_physical_shapes_and_selected_math(self):
        import torch
        model=self.fake_mlp()
        x=torch.randn(2,3,5)
        ids=np.array([0,2,3,4,5,7,8,10,11,12,14,15])
        with torch.no_grad():
            d=model.down_proj.weight[:,ids].clone()
            intermediate=torch.nn.functional.silu(model.gate_proj(x))*model.up_proj(x)
            expected=torch.nn.functional.linear(intermediate[:,:,ids],d)
            old=probe.runtime._parameter_count(model)
            probe.narrow_ffn(model,ids,d.numpy())
            self.assertEqual(model.intermediate_size,12)
            self.assertEqual(tuple(model.gate_proj.weight.shape),(12,5))
            self.assertEqual(tuple(model.up_proj.weight.shape),(12,5))
            self.assertEqual(tuple(model.down_proj.weight.shape),(5,12))
            self.assertEqual(old-probe.runtime._parameter_count(model),3*4*5)
            torch.testing.assert_close(model(x),expected)
            probe.replace_down(model,np.zeros((5,12),dtype=np.float32))
            torch.testing.assert_close(model(x),torch.zeros_like(expected))

    def test_native_switchback_and_collapse(self):
        import torch
        original=self.fake_mlp()
        x=torch.randn(2,3,5)
        ids=np.array([2,3,6,7,9,12,14,15])
        with torch.no_grad():
            before=original(x)
            base_count=probe.runtime._parameter_count(original)
            d=original.down_proj.weight[:,ids].clone().numpy()
            z=original.act_fn(original.gate_proj(x))*original.up_proj(x)
            fast_expected=torch.nn.functional.linear(z[:,:,ids],torch.as_tensor(d))
            duo=probe.make_native_switchback(original,ids,d)
            self.assertEqual(probe.runtime._parameter_count(duo),base_count+5*8)
            torch.testing.assert_close(duo(x),before)
            duo.mode="fast"
            torch.testing.assert_close(duo(x),fast_expected)
            compact=probe.collapse_native_switchback(duo)
            self.assertEqual(probe.runtime._parameter_count(compact),3*5*8)
            torch.testing.assert_close(compact(x),fast_expected)

    def test_reject_duplicate_channel(self):
        model=self.fake_mlp()
        with self.assertRaises(ValueError):
            probe.narrow_ffn(model,np.array([1,1]),np.zeros((5,2),dtype=np.float32))

    def test_synthetic_hooks_capture_nonpadding_rows(self):
        import torch
        from torch import nn
        layers={1:nn.Module(),2:nn.Module()}
        for sub in layers.values():sub.mlp=self.fake_mlp()
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers=nn.ModuleList(list(layers.values()))
                self.embed=nn.Embedding(6,5)
            def forward(self,input_ids,attention_mask,**kwargs):
                h=self.embed(input_ids)
                for sub in self.layers:h=sub.mlp(h)
                return h
        class Encoded(dict):
            def to(self,device):return Encoded({k:v.to(device) for k,v in self.items()})
        class Tokenizer:
            pad_token_id=0
            def __call__(self,texts,**kwargs):
                ids=torch.tensor([[1,2,3] if len(p)>1 else [1,2,0] for p in texts])
                return Encoded(input_ids=ids,attention_mask=ids.ne(0).long())
        result=probe.capture_teacher(Net(),Tokenizer(),layers,["a","abc","def"],batch_size=2)
        self.assertEqual(set(result),{1,2})
        self.assertEqual(result[1][0].shape,(8,16))
        self.assertEqual(result[1][1].shape,(8,5))


if __name__=="__main__":unittest.main()
