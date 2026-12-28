import unittest
from itertools import product
from experiments.heterogeneous_ffn_probe import allocate_widths

class WidthAllocationTest(unittest.TestCase):
    def test_matched_budget_exact_optimum(self):
        costs=[{1:10,2:5,3:0},{1:1,2:.9,3:0},{1:7,2:3,3:0}]
        result=allocate_widths(costs,6,[1,2,3])
        expected=min((sum(c[w] for c,w in zip(costs,p)),p) for p in product([1,2,3],repeat=3) if sum(p)==6)
        self.assertEqual(result["sum_width"],6)
        self.assertEqual(result["cost"],expected[0])
        self.assertEqual(tuple(result["widths"]),expected[1])
    def test_budget_unavailable(self):
        for budget in (2,5,7):
            with self.assertRaises(ValueError): allocate_widths([{2:1,3:0}]*2,budget,[2,3] if budget!=5 else [1,4])
    def test_bad_cost(self):
        with self.assertRaises(ValueError): allocate_widths([{1:float("nan"),2:0}],2,[1,2])

class WidthRestoreTest(unittest.TestCase):
    def test_exact_parameter_restoration(self):
        try: import torch
        except ImportError: self.skipTest("optional native torch")
        import numpy as np
        from types import SimpleNamespace
        from experiments.compact_native_probe import make_native_switchback
        from experiments.heterogeneous_ffn_probe import restore_switchback
        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.intermediate_size=8
                self.act_fn=torch.nn.functional.silu
                self.gate_proj=torch.nn.Linear(3,8,bias=False)
                self.up_proj=torch.nn.Linear(3,8,bias=False)
                self.down_proj=torch.nn.Linear(8,3,bias=False)
        m=MLP()
        before={k:v.detach().clone() for k,v in m.state_dict().items()}
        idx=np.array([1,2,5,7])
        layer=SimpleNamespace(mlp=make_native_switchback(m,idx,m.down_proj.weight.detach().numpy()[:,idx]))
        restore_switchback(layer,idx)
        for k,v in layer.mlp.state_dict().items():
            self.assertTrue(torch.equal(v,before[k]))
