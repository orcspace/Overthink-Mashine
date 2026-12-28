import unittest
import numpy as np

from experiments import switchback_ffn_probe as s
from experiments.compact_ffn_probe import pack,forward


class SwitchbackTests(unittest.TestCase):
    def test_full_and_fast_sharing_and_counts(self):
        rng=np.random.default_rng(211)
        g=rng.normal(size=(16,5)).astype(np.float32)
        u=rng.normal(size=(16,5)).astype(np.float32)
        d=rng.normal(size=(5,16)).astype(np.float32)
        x=rng.normal(size=(3,5)).astype(np.float32)
        chosen=np.array([2,3,6,7,9,12,14,15])
        compact=pack(g,u,d,chosen)
        # A deliberately different fast down is preserved independently.
        dfast=compact[2]*np.float32(.7)
        dual=s.create_switchback(g,u,d,chosen,dfast)
        np.testing.assert_allclose(dual.execute(x,"full"),forward(x,g,u,d),atol=1e-5,rtol=1e-5)
        np.testing.assert_array_equal(dual.execute(x,"fast"),forward(x,compact[0],compact[1],dfast))
        self.assertTrue(np.shares_memory(dual.gate_full,dual.gate_full[:8]))
        counts=dual.counts()
        self.assertEqual(counts["stored"],3*5*16+5*8)
        self.assertEqual(counts["fast_active"],3*5*8)
        self.assertEqual(counts["full_active"],3*5*16)
        with self.assertRaises(ValueError):dual.execute(x,"unknown")

    def test_reject_invalid_selection(self):
        g=np.zeros((16,4),np.float32);d=g.T.copy()
        with self.assertRaises(ValueError):
            s.create_switchback(g,g,d,np.array([1,1]),np.zeros((4,2),np.float32))

    def test_qwen_architecture_counts(self):
        c=s.architecture_counts()
        self.assertEqual(c["switchback_stored_text"],812948288)
        self.assertEqual(c["fast_nominal_active_text"],691837760)
        self.assertEqual(c["full_nominal_active_text"],752393024)


if __name__=="__main__":unittest.main()
