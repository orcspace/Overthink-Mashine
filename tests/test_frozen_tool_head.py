"""Decision/name/binder composition tests; no actual model or tools."""
import json
import sys
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmarks'))
from evaluate_relay import load_jsonl
from frozen_tool_head import load_tool_labels,choose_threshold,evaluate

class FrozenToolHeadTest(unittest.TestCase):
    def setUp(self): self.spec=json.loads((ROOT/'benchmarks'/'relay_tools.json').read_text())

    def test_train_labels_cover_only_train_tools(self):
        train=load_jsonl(ROOT/'benchmarks'/'reflex_training.jsonl')
        labels=load_tool_labels(train,self.spec)
        self.assertEqual(len(labels),60)
        self.assertEqual(set(labels.values()),set(self.spec['tools']))
        self.assertTrue(all(row['decision']=='TOOL' for row in train if row['id'] in labels))

    def test_dev_name_threshold_prefers_no_wrong_emissions(self):
        dev=[{'id':'a','expected':{'decision':'TOOL','tool':'set_timer'}},
             {'id':'b','expected':{'decision':'TOOL','tool':'set_volume'}}]
        rows=[{'id':'a','candidate_tool':'set_timer','probability':.9,'margin':.8},
              {'id':'b','candidate_tool':'open_app','probability':.7,'margin':.4}]
        out=choose_threshold(dev,rows)
        self.assertEqual(out['dev_accepted_correct'],1)
        self.assertEqual(out['dev_accepted_wrong'],0)

    def test_joined_binder_cannot_try_other_tool_after_wrong_retrieval(self):
        cases=[{'id':'a','language':'en','stage':'final','conversation':[{'role':'user','content':'Open the calculator.'}],
                'expected':{'decision':'TOOL','tool':'open_app','arguments':{'app':'calculator'}}},
               {'id':'b','language':'en','stage':'final','conversation':[{'role':'user','content':'Set volume to 55 percent.'}],
                'expected':{'decision':'TOOL','tool':'set_volume','arguments':{'percent':55}}}]
        rows=[{'id':'a','candidate_tool':'set_timer','probability':1.,'margin':1.},
              {'id':'b','candidate_tool':'set_volume','probability':1.,'margin':1.}]
        decisions=[{'id':'a','decision':'TOOL'},{'id':'b','decision':'TOOL'}]
        result=evaluate(cases,rows,decisions,{'tool_prob':.5,'tool_margin':.1},self.spec)
        self.assertEqual(result['gold_tool_raw_name_correct'],1)
        self.assertEqual(result['decision_and_name_wrong_proposals'],1)
        self.assertEqual(result['typed_candidate_binder_proposals'],1)
        self.assertEqual(result['typed_candidate_binder_exact'],1)
        self.assertEqual(result['typed_candidate_binder_wrong'],0)
        self.assertEqual(result['typed_candidate_binder_fallback_cases'],1)
        # If upstream abstains, otherwise valid retrieved names cannot bind.
        decisions[1]['decision']='CLARIFY'
        result=evaluate(cases,rows,decisions,{'tool_prob':.5,'tool_margin':.1},self.spec)
        self.assertEqual(result['typed_candidate_binder_proposals'],0)

if __name__=='__main__':unittest.main()
