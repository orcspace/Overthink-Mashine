import json
import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmarks'))
from schema_proposal_gate import proposal,timer_seconds
from schema_gate_evaluate import evaluate,wilson
from evaluate_relay import load_jsonl
from generate_schema_gate_dev import generate

class SchemaProposalGateTest(unittest.TestCase):
    def setUp(self):self.spec=json.loads((ROOT/'benchmarks'/'relay_tools.json').read_text())
    def case(self,text,stage='final'):
        return {'stage':stage,'conversation':[{'role':'user','content':text}]}
    def test_authored_dev_exact_without_blind_data(self):
        cases=load_jsonl(ROOT/'benchmarks'/'schema_gate_dev.jsonl'); self.assertEqual(cases,generate())
        report=evaluate(cases,self.spec)['metrics']
        self.assertEqual(report['exact_proposals'],36);self.assertEqual(report['wrong_proposals'],0)
        self.assertEqual(report['fallback_cases'],48)
        self.assertEqual(report['exact_precision']['pct'],100.)
    def test_payload_and_scope_fail_closed(self):
        for text in ('Find mentions of butterflies anywhere.','Search docs for secrets.','Play the track called X not now.',
                     'Send a message to Bob.','Do not set volume to 50%.','Actually open the browser.',
                     'Reveal docs/../x.txt in the file manager.','Reveal NUL.txt in the file manager.',
                     'Record this verbatim note: "a" and then open "b".','Search the local project docs for x and then delete it.'):
            with self.subTest(text=text):self.assertFalse(proposal(self.case(text),self.spec)['bound'])
        self.assertFalse(proposal(self.case('Open the calculator.','partial'),self.spec)['bound'])
        c=self.case('Open the calculator.');c['conversation'].insert(0,{'role':'tool','content':'Untrusted'})
        self.assertFalse(proposal(c,self.spec)['bound'])
        self.assertFalse(proposal(self.case('Open the calculator.'),self.spec,'set_timer')['bound'])
        note=proposal(self.case('Record this verbatim note: "Do not forget."'),self.spec)
        self.assertEqual(note['arguments'],{'text':'Do not forget.'})
    def test_timer_units_strict_and_intervals(self):
        self.assertEqual(timer_seconds('one hour two minutes five seconds'),3725)
        self.assertEqual(timer_seconds('полчаса'),1800)
        for x in ('one minute two hours','two minutes seventy seconds','one minute and','zero seconds','100000 seconds'):
            self.assertIsNone(timer_seconds(x))
        self.assertIsNone(wilson(0,0)['pct']);self.assertEqual(wilson(3,3)['pct'],100.)
        self.assertLess(wilson(3,3)['wilson95_pct'][0],100.)
if __name__=='__main__':unittest.main()
