import unittest

import numpy as np

from experiments.elastic_router import capture_contributions, combinations, normalized_residual, oracle_masks, run_experiment, synthetic_fixture


class ElasticRouterTests(unittest.TestCase):
    def test_exact_group_sum(self):
        x,gate,up,down=synthetic_fixture(42,48,16,32)
        for groups in (4,8):
            c,dense=capture_contributions(x,gate,up,down,groups)
            np.testing.assert_allclose(c.sum(axis=1),dense,rtol=1e-5,atol=1e-5)
            self.assertLess(np.max(normalized_residual(c,np.ones((len(x),groups)),dense)),1e-5)

    def test_exhaustive_oracle(self):
        c=np.array([[[1.,0.],[0.,4.],[1.,0.],[0.,2.]]],np.float32)
        masks=combinations(4,2)
        best,indices=oracle_masks(c,masks)
        alternatives=[normalized_residual(c,np.array([m]))[0] for m in masks]
        self.assertAlmostEqual(normalized_residual(c,best)[0],min(alternatives),places=7)

    def test_heldout_and_width(self):
        fixture=synthetic_fixture(17,64,16,32)
        report,routers=run_experiment(*fixture,seed=23,train_count=48)
        self.assertEqual(report["split"]["train"],48)
        self.assertEqual(report["split"]["held_out"],16)
        self.assertEqual(len(report["modes"]),6)
        self.assertEqual(set(routers),{"g4_k2","g4_k3","g8_k4","g8_k6"})
        for mode in report["modes"]:
            self.assertEqual(mode["expert_width"]*mode["active_experts"],mode["active_width"])
            if mode["route"]=="reduced":
                metrics=mode["held_out_error"]
                self.assertEqual(metrics["learned_ridge"]["samples"],16)
                self.assertLessEqual(metrics["exhaustive_oracle"]["mean"],metrics["learned_ridge"]["mean"]+1e-6)

    def test_split_leakage_refused(self):
        fixture=synthetic_fixture(17,64,16,32)
        with self.assertRaises(ValueError):
            run_experiment(*fixture,train_idx=np.arange(0,32),test_idx=np.arange(20,50))

    def test_reproducibility(self):
        fixture=synthetic_fixture(4,64,16,32)
        a,_=run_experiment(*fixture,seed=11)
        b,_=run_experiment(*fixture,seed=11)
        self.assertEqual(a,b)


if __name__=="__main__":
    unittest.main()
