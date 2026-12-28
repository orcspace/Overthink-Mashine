import importlib.util
import unittest
import numpy as np
from experiments.recurrent_adapter_probe import make_splits, model_classes

class GraphSplitTest(unittest.TestCase):
    def test_disjoint_exact_labels(self):
        splits=make_splits(8,(30,10,20),17)
        graphs=[]
        for split in splits:
            graphs.extend(tuple(row) for row in split['mapping'])
            mapping=split['mapping']; anchor=split['anchor']; ix=np.arange(len(anchor))
            current=anchor.copy()
            for k in range(3):
                current=mapping[ix,current]; np.testing.assert_array_equal(current,split['targets'][:,k])
            np.testing.assert_array_equal(np.take_along_axis(mapping,split['src'],axis=1),split['dst'])
        self.assertEqual(len(graphs),len(set(graphs)))

@unittest.skipUnless(importlib.util.find_spec('torch') is not None,'Optional Torch unavailable')
class ResidualCellTest(unittest.TestCase):
    def test_zero_gate_bypass_and_grad(self):
        import torch
        torch.manual_seed(7); torch.set_num_threads(2)
        Cell,Iterative,Direct=model_classes(); cell=Cell(12)
        h=torch.randn(3,12,requires_grad=True);src=torch.randn(3,8,12);dst=torch.randn(3,8,12)
        y=cell(h,src,dst);self.assertTrue(torch.equal(y,h))
        y.sum().backward(); self.assertNotEqual(float(cell.gate.grad),0.)
        self.assertTrue(torch.equal(cell.q.weight.grad,torch.zeros_like(cell.q.weight.grad)))
        with torch.no_grad(): cell.gate.fill_(.25)
        cell.zero_grad();cell(h,src,dst).sum().backward()
        self.assertGreater(float(cell.q.weight.grad.abs().sum()),0.)
        model=Iterative(8,12,True);src=torch.arange(8)[None,:];dst=src.roll(1,1);anchor=torch.tensor([3])
        for steps in range(4):
            logits=model.logits(src,dst,anchor,steps)
            self.assertEqual(logits.shape,(1,steps+1,8))
            self.assertTrue(torch.equal(logits[:,0],logits[:,-1]))
        # No cross-example persistent state and permutation equivariance over edge rows.
        with torch.no_grad():model.cells[0].gate.fill_(.25)
        first=model.logits(src,dst,anchor,3);model.logits(src,dst,torch.tensor([4]),3)
        second=model.logits(src,dst,anchor,3)
        self.assertTrue(torch.equal(first,second))
        third=model.logits(src.flip(-1),dst.flip(-1),anchor,3)
        torch.testing.assert_close(first,third)
