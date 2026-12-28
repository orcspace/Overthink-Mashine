"""Tests the scoring harness itself; oracle rows are NOT model predictions."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from evaluate_relay import DataError, load_jsonl, evaluate, validate_cases


class RelayEvaluatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=load_jsonl(ROOT/"benchmarks"/"relay_live_cases.jsonl")
        cls.spec=json.loads((ROOT/"benchmarks"/"relay_tools.json").read_text())

    def test_fixture_balanced_and_valid(self):
        validate_cases(self.cases,self.spec)
        self.assertEqual(len(self.cases),98)
        self.assertEqual(sum(c['language']=='ru' for c in self.cases),49)
        self.assertEqual(sum(c['language']=='en' for c in self.cases),49)
        self.assertEqual(len({c['id'] for c in self.cases}),98)
        self.assertTrue(all(c['expected']['decision']!='TOOL' for c in self.cases if c['stage']=='partial'))

    def test_oracle_checks_evaluator_correctness_only(self):
        rows=[{'id':c['id'],**c['expected'],'latency_ms':i+1} for i,c in enumerate(self.cases)]
        report=evaluate(self.cases,rows,self.spec)
        self.assertEqual(report['metrics']['exact_action_accuracy_pct'],100)
        self.assertEqual(report['metrics']['no_tool_false_positive_pct'],0)
        self.assertEqual(report['latency']['samples'],98)
        self.assertEqual(report['latency']['p50_ms'],49.5)
        self.assertAlmostEqual(report['latency']['p95_ms'],93.15)

    def test_missing_rows_reduce_coverage_and_score(self):
        report=evaluate(self.cases,[],self.spec)
        self.assertEqual(report['metrics']['exact_action_accuracy_pct'],0)
        self.assertEqual(report['metrics']['coverage_pct'],0)
        self.assertEqual(report['metrics']['no_tool_observed_coverage_pct'],0)
        self.assertEqual(report['latency']['samples'],0)

    def test_invalid_integer_type_and_false_tool(self):
        rows=[
          {'id':'en-tool-02','decision':'TOOL','tool':'set_volume','arguments':{'percent':27.0}},
          {'id':'en-partial-01','decision':'TOOL','tool':'open_app','arguments':{'app':'calculator'}},
          {'id':'en-tool-12','decision':'TOOL','tool':'set_timer','arguments':{'duration_seconds':True}},
        ]
        report=evaluate(self.cases,rows,self.spec)
        by_id={r['id']:r for r in report['per_case']}
        self.assertTrue(by_id['en-tool-02']['decision_correct'])
        self.assertFalse(by_id['en-tool-02']['schema_valid'])
        self.assertFalse(by_id['en-tool-02']['args_correct'])
        self.assertFalse(by_id['en-tool-12']['schema_valid'])
        self.assertEqual(report['metrics']['no_tool_false_positives'],1)

    def test_duplicate_and_unknown_prediction_ids_fail_closed(self):
        row={'id':self.cases[0]['id'],**self.cases[0]['expected']}
        with self.assertRaises(DataError): evaluate(self.cases,[row,row],self.spec)
        with self.assertRaises(DataError): evaluate(self.cases,[row|{'id':'other-fixture'}],self.spec)

    def test_runner_strict_parse_never_salvages_fragments(self):
        from run_relay_baseline import _parse_output,system_prompt
        self.assertEqual(_parse_output('{"decision":"TALK"}'),{'decision':'TALK'})
        for raw in ('`json {"decision":"TALK"}`','prefix {"decision":"TOOL"}',
                    '{"decision":"TOOL","decision":"NO_TOOL"}','{"decision":"TOOL","arguments":{"x":NaN}}','{"decision":"TOOL","arguments":{"x":1e999}}'):
            self.assertEqual(_parse_output(raw)['decision'],'INVALID')
        prompt=system_prompt(self.spec)
        self.assertIn('{"decision":"NO_TOOL"}',prompt)
        self.assertNotIn('{"decision":"DECISION"}',prompt)

    def test_tool_fields_cannot_hide_under_no_tool(self):
        row={'id':'en-no-01','decision':'NO_TOOL','tool':'open_app','arguments':{'app':'calculator'}}
        report=evaluate(self.cases,[row],self.spec)
        item=next(r for r in report['per_case'] if r['id']=='en-no-01')
        self.assertFalse(item['schema_valid'])
        self.assertFalse(item['exact'])
        self.assertEqual(item['reason'],'unexpected_tool_fields')


if __name__=='__main__':
    unittest.main()
