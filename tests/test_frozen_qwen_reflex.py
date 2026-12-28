"""Test the benchmark's split/selection behavior; no native weights needed."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from frozen_qwen_reflex import choose_depth, select_backbone


class FrozenReflexTest(unittest.TestCase):
    def test_depth_selection_prefers_safety_recall_then_smallest(self):
        def result(fp, recall):
            return {'dev_report': {'metrics': {'non_tool_false_positives': fp,
                                                'correct_tool_decisions': recall}}}
        self.assertEqual(choose_depth({6: result(1, 8), 12: result(0, 5), 24: result(0, 4)}), 12)
        self.assertEqual(choose_depth({6: result(0, 5), 12: result(0, 5), 24: result(0, 5)}), 6)
        # Heldout values are irrelevant even if present in input dictionaries.
        f={6: result(0, 5), 12: result(0, 4)}
        f[6]['heldout']={'accuracy': 0}; f[12]['heldout']={'accuracy': 100}
        self.assertEqual(choose_depth(f), 6)

    def test_native_family_required(self):
        class Config: model_type='unsupported'
        class Model: config=Config()
        with self.assertRaisesRegex(ValueError,'Qwen 3.5 only'):
            select_backbone(Model())


if __name__ == '__main__':
    unittest.main()
