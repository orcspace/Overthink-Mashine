"""Tests provenance/budget arithmetic without loading a native checkpoint."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmarks'))
from qwen3_small_challenger import budget,safe_provenance,APPROVED_BYTES,MODEL,REVISION
from run_relay_baseline import system_prompt

class SmallChallengerTest(unittest.TestCase):
    def test_two_budget_denominators_distinguished(self):
        r=budget(751_000_000,596_000_000)
        self.assertFalse(r['stored_core_plus_asr_tts_fits_1b'])
        self.assertTrue(r['unique_loaded_core_plus_asr_tts_fits_1b'])
        self.assertEqual(r['unique_core_plus_asr_tts_head_reserve'],596_000_000+238_000_000+r['two_piper_serialized_tensor_elements']+2_000_000)
        self.assertGreater(r['remaining_for_other_learned_components_after_reserve'],0)
    def test_provenance_rejects_wrong_pin_or_cap_before_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'provenance.json'
            for r in ({'source_model':MODEL,'revision':'other','selected_bytes':1},
                      {'source_model':MODEL,'revision':REVISION,'selected_bytes':APPROVED_BYTES+1}):
                p.write_text(json.dumps(r))
                with self.assertRaisesRegex(ValueError,'Pinned checkpoint provenance mismatch'):safe_provenance(root,p)
    def test_prompt_hash_is_exact_previous_native_benchmark(self):
        spec=json.loads((ROOT/'benchmarks'/'relay_tools.json').read_text())
        report=json.loads((ROOT/'experiments'/'qwen35_phaseweave_routing_report.json').read_text())
        self.assertEqual(hashlib.sha256(system_prompt(spec).encode()).hexdigest(),report['prompt_sha256'])
        self.assertEqual(len(report['case_ids']),18)
if __name__=='__main__':unittest.main()
