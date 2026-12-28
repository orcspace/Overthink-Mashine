"""Unit checks for deterministic expanded corpus/decontamination protocol."""
import json
import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmarks'))
from expanded_frozen_reflex import validate_training,decontaminate,select_training_variant
from generate_reflex_expanded_training import generate
from evaluate_relay import load_jsonl

class ExpandedReflexTest(unittest.TestCase):
    def test_generator_matches_frozen_training_without_reading_holdout(self):
        path=ROOT/'benchmarks'/'reflex_expanded_training.jsonl'
        rows=generate();self.assertEqual(rows,load_jsonl(path))
        self.assertEqual(len(rows),860)
        spec=json.loads((ROOT/'benchmarks'/'relay_tools.json').read_text())
        validate_training(rows,spec,True)
        self.assertEqual(sum(r['language']=='ru' for r in rows),430)
        self.assertEqual(sum(r['decision']=='TOOL' for r in rows),216)

    def test_variant_choice_uses_development_safety_first(self):
        def data(fp,wrong,exact,recall,acc):
            return {'decision':{'metrics':{'non_tool_false_positives':fp,'correct_tool_decisions':recall,'decision_accuracy_pct':acc}},
                    'tool_retrieval_and_binder':{'typed_candidate_binder_wrong':wrong,'typed_candidate_binder_exact':exact}}
        self.assertEqual(select_training_variant({'small_original_only':data(0,0,1,3,50),
                                                 'expanded_new_only':data(1,0,8,9,90)}),'small_original_only')
        self.assertEqual(select_training_variant({'small_original_only':data(0,0,1,3,50),
                                                 'expanded_new_only':data(0,0,2,3,50)}),'expanded_new_only')
        self.assertEqual(select_training_variant({'small_original_only':data(0,0,1,3,50),
                                                 'expanded_new_only':data(0,0,1,3,50)}),'small_original_only')

    def test_overlap_elimination_keeps_tests_intact_and_never_reads_labels(self):
        train=lambda i,t:{'id':i,'text':t}
        case=lambda t:{'conversation':[{'content':t}]}
        sm=[train('1','alpha'),train('2','beta'),train('3','new')]
        ex=[train('4','alpha'),train('5','gamma'),train('6','xyz')]
        dev=[case('beta'),case('development')]
        old=[case('gamma')];new=[case('new'),case('development')]
        s,e,d,report=decontaminate(sm,ex,dev,old,new)
        self.assertEqual([r['id'] for r in s],['1'])
        self.assertEqual([r['id'] for r in e],['6'])
        self.assertEqual(d,[dev[0]])
        self.assertEqual(report['removed_small'],2)
        self.assertEqual(report['removed_expanded'],2)
        self.assertEqual(report['removed_dev'],1)
        self.assertEqual(report['preserved_independent_holdout'],2)
        # Input cases have no expected fields; filtering cannot use labels.
        self.assertEqual(new,[case('new'),case('development')])

if __name__=='__main__':unittest.main()
