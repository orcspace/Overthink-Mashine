import json
from pathlib import Path
import unittest

class CompareBudgetTest(unittest.TestCase):
    def test_analytic_crossovers(self):
        r=json.loads(Path("experiments/hybrid_vs_dense_memory_budget.json").read_text())
        self.assertEqual(r["hybrid_kv_bytes_per_token"],12288)
        self.assertEqual(r["dense_kv_bytes_per_token"],114688)
        fixed=r["hybrid_fixed_state_bytes"]
        h=r["hybrid_raw_weight_bytes"];d=r["dense_raw_weight_bytes"]
        for copies,threshold in r["first_context_length_hybrid_raw_total_smaller"].items():
            c=int(copies)
            self.assertGreaterEqual(h+c*(fixed+(threshold-1)*12288),d+c*(threshold-1)*114688)
            self.assertLess(h+c*(fixed+threshold*12288),d+c*threshold*114688)
        for row in r["rows"]:
            self.assertEqual(row["dense_cache_bytes"],row["tokens"]*114688)
            self.assertEqual(row["hybrid_cache_bytes"],fixed+row["tokens"]*12288)
