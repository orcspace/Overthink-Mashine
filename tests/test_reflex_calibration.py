import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from reflex_calibration import risk_policy,apply_policy,choose_tool_threshold,validate_split,matched_fixture_ids
from evaluate_relay import load_jsonl


class ReflexCalibrationTest(unittest.TestCase):
    def test_split_exact_overlap_is_zero(self):
        training=load_jsonl(ROOT/"benchmarks"/"reflex_training.jsonl")
        dev=load_jsonl(ROOT/"benchmarks"/"reflex_dev.jsonl")
        test=load_jsonl(ROOT/"benchmarks"/"relay_live_cases.jsonl")
        self.assertEqual(len(training),230)
        self.assertEqual(len(dev),60)
        self.assertEqual(len(test),98)
        matched=matched_fixture_ids(test)
        self.assertEqual(len(matched),18)
        self.assertTrue(all(x.endswith("-02") for x in matched))
        self.assertEqual(validate_split(training,dev,test),{"train_dev":0,"train_test":0,"dev_test":0})
        with self.assertRaisesRegex(ValueError,"Split overlap"):
            validate_split(training+[{"id":"overlap-fixture","text":dev[0]["conversation"][-1]["content"],
                                      "language":"en","decision":"NO_TOOL"}],dev,test)
        with self.assertRaisesRegex(ValueError,"Duplicate case ID"):
            validate_split(training+[training[0]],dev,test)
        with self.assertRaisesRegex(ValueError,"Invalid training row"):
            validate_split(training+[{"id":"malformed","text":"x","language":"en","decision":"INVALID"}],dev,test)

    def test_classifier_never_directly_authorizes_execution(self):
        self.assertEqual(risk_policy("TOOL","partial","read_only",True,True),"WAIT_FOR_FINAL")
        self.assertEqual(risk_policy("TOOL","final","local_reversible",False,True),
                         "DEFER_TO_ARGUMENT_AND_SCHEMA_VALIDATOR")
        self.assertEqual(risk_policy("TOOL","final","external_side_effect",True,False),"REQUIRE_OWNER_CONFIRMATION")
        self.assertEqual(risk_policy("TOOL","final",None,True,False),"REQUIRE_TRUSTED_RISK_CLASSIFICATION")
        self.assertEqual(risk_policy("TOOL","final","unknown",True,True),"REQUIRE_TRUSTED_RISK_CLASSIFICATION")
        self.assertEqual(risk_policy("TOOL","final","forbidden",True,True),"NO_EXECUTION")
        self.assertEqual(risk_policy("TOOL","final","destructive",True,True),"HAND_TO_AUTHORIZED_TOOL_BROKER")
        self.assertEqual(risk_policy("STOP","final"),"REQUEST_QUEUE_STOP")
        self.assertEqual(risk_policy("NO_TOOL","final"),"NO_EXECUTION")

    def test_threshold_selection_prefers_zero_false_positives(self):
        def score(i,expected,prob,margin):
            return {"id":i,"expected":expected,"candidate":"TOOL","top_probability":prob,"margin":margin,"stage":"final"}
        dev=[score('a','TOOL',.9,.7),score('b','TOOL',.6,.36),score('c','TALK',.5,.25)]
        result=choose_tool_threshold(dev)
        self.assertEqual(result['development_metrics']['non_tool_false_positives'],0)
        self.assertEqual(result['development_metrics']['correct_tool_decisions'],2)
        # Confidence gates only select a candidate or ask; no argument execution.
        selected=apply_policy(dev[0],result['tool_prob'],result['tool_margin'])
        self.assertEqual(selected['decision'],'TOOL')
        self.assertEqual(selected['policy_stage'],'DEFER_TO_ARGUMENT_AND_SCHEMA_VALIDATOR')
        partial=apply_policy(dev[0]|{'stage':'partial'},0,0)
        self.assertEqual(partial['decision'],'NO_TOOL')
        self.assertEqual(partial['policy_stage'],'WAIT_FOR_FINAL')

if __name__=='__main__':unittest.main()
