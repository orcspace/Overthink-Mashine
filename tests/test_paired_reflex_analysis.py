import copy
import json
import unittest
from pathlib import Path

from benchmarks.paired_reflex_analysis import compare, paired, wilson


class PairedReflexAnalysisTests(unittest.TestCase):
    def test_intervals_and_discordance(self):
        self.assertIsNone(wilson(0,0)["rate_pct"])
        self.assertAlmostEqual(wilson(1,1)["wilson95_pct"][1],100)
        self.assertEqual(paired([False]*3,[True]*3)["paired_exact_mcnemar_p"],.25)
        self.assertEqual(paired([False],[False])["paired_exact_mcnemar_p"],1)
        self.assertEqual(paired([True,False],[False,True])["reflex_only_correct"],1)
        with self.assertRaises(ValueError):
            wilson(2,1)

    def test_real_report_alignment(self):
        dense=json.loads(Path("experiments/qwen35_full98_baseline_report.json").read_text())
        reflex=json.loads(Path("benchmarks/reports/frozen_qwen_reflex_joint.json").read_text())
        report=compare(dense,reflex)["all_cases"]
        self.assertEqual(report["decision_accuracy"]["baseline"]["count"],45)
        self.assertEqual(report["decision_accuracy"]["reflex"]["count"],84)
        self.assertEqual(report["avoid_false_tool_proposal"]["reflex"]["count"],61)
        corrupt=copy.deepcopy(reflex)
        corrupt["selected_decision_rows"][0]["expected"]="NO_TOOL"
        with self.assertRaises(ValueError):
            compare(dense,corrupt)
        corrupt=copy.deepcopy(reflex)
        corrupt["source_sha256"]["heldout"]="wrong"
        with self.assertRaises(ValueError):
            compare(dense,corrupt)
        corrupt=copy.deepcopy(reflex)
        corrupt["selected_decision_rows"].append(corrupt["selected_decision_rows"][0])
        with self.assertRaises(ValueError):
            compare(dense,corrupt)


if __name__=="__main__":
    unittest.main()
