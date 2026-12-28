import json
from pathlib import Path
import unittest
from experiments.hybrid_budget import budget


class HybridBudgetTests(unittest.TestCase):
    def test_explicit_shapes_and_cache_scaling(self):
        cfg={"layer_types":["linear_attention","full_attention","linear_attention"],"num_hidden_layers":3,
             "hidden_size":8,"intermediate_size":16,"linear_num_key_heads":2,"linear_key_head_dim":4,
             "linear_num_value_heads":2,"linear_value_head_dim":3,"linear_conv_kernel_dim":4,
             "num_key_value_heads":1,"head_dim":4,"vocab_size":32}
        r=budget(cfg,[10,11],fast_width=8,text_params=10000)
        self.assertEqual(r["gdn_conv_shape_per_layer"],[1,22,4])
        self.assertEqual(r["gdn_recurrent_shape_per_layer"],[1,2,4,3])
        self.assertEqual(r["cache"][0]["conv_bytes"],352)
        self.assertEqual(r["cache"][0]["gdn_state_bytes"],192)
        self.assertEqual(r["cache"][0]["kv_bytes"],160)
        self.assertEqual(r["cache"][1]["one_cache_total_bytes"]-r["cache"][0]["one_cache_total_bytes"],16)
        self.assertEqual(r["weights"]["switchback_stored_text_params"],10064)
        self.assertEqual(r["macs_per_generated_token"]["saved_ffn_only"],192)
        with self.assertRaises(ValueError):
            budget(cfg,[0],fast_width=8)
        with self.assertRaises(ValueError):
            budget(cfg,[1],fast_width=20)

    def test_actual_native_inventory_accounting(self):
        x=json.loads(Path("experiments/native_cache_inventory_report.json").read_text())
        q=x["native_cache_inventory"]
        comparison=x["formula_comparison"]
        self.assertTrue(comparison["prefill_exact_match"])
        self.assertTrue(comparison["cached_exact_match"])
        self.assertEqual(comparison["prefill_predicted_bytes"],q["prefill"]["logical_bytes"])
        self.assertEqual(comparison["cached_predicted_bytes"],q["after_cached_step"]["logical_bytes"])
        self.assertEqual(comparison["cached_predicted_bytes"]-comparison["prefill_predicted_bytes"],24576)
