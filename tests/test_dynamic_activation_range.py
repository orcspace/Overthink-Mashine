import unittest
from overthink import runtime
from experiments.dynamic_activation_range_diagnostic import run

@unittest.skipUnless(runtime.available_capabilities()["runtime_available"],"optional native dependencies")
class DynamicRangeTest(unittest.TestCase):
    def test_dense_and_fixed_weight_same_row(self):
        report=run()
        self.assertLess(report["dense_same_row_max_abs"],1e-5)
        self.assertLess(report["fixed_weight_only_dequant_same_row_max_abs"],1e-5)
        self.assertGreaterEqual(report["dynamic_int8_same_row_max_abs"],0.)
