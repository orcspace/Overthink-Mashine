"""Learned slot corpus, boundary decoding, typing and gate unit checks."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'benchmarks'))
from evaluate_relay import load_jsonl
from reflex_benchmark import normalized
from generate_learned_slot_corpus import generate
from learned_slot_gate import bio_labels,corpus_validate,normalize_slot,choose_spans,tokens,precompute,calibrate

class LearnedSlotGateTest(unittest.TestCase):
    def setUp(self):self.spec=json.loads((ROOT/'benchmarks'/'relay_tools.json').read_text())
    def test_independent_generated_corpus_exact_span_labels(self):
        sets=[]
        for split,n in [('train',748),('dev',264)]:
            cases=load_jsonl(ROOT/'benchmarks'/f'learned_slot_{split}.jsonl')
            self.assertEqual(cases,generate(split));self.assertEqual(len(cases),n)
            corpus_validate(cases,self.spec);sets.append({normalized(c['conversation'][-1]['content']) for c in cases})
        self.assertFalse(sets[0]&sets[1])
    def test_bio_boundary_preserves_literal_punctuation(self):
        text='Save note “A: test.”';begin=text.index('A');end=text.index('”')
        case={'conversation':[{'content':text}],'spans':[{'slot':'text','start':begin,'end':end}]}
        ts,labels=bio_labels(case)
        kept=[t for t,l in zip(ts,labels) if l!='O']
        self.assertEqual(text[kept[0][1]:kept[-1][2]],'A: test.')
        self.assertEqual(labels[3],'B-text')
        self.assertEqual(normalize_slot('text','“A: test.”',{}),'A: test.')
        self.assertIsNone(normalize_slot('path','../../private.txt',{}))
        self.assertIsNone(normalize_slot('path','NUL.txt',{}))
        self.assertEqual(normalize_slot('percent','forty two',{}),42)
        self.assertEqual(normalize_slot('duration_seconds','one minute twenty seconds',{}),80)
        self.assertIs(normalize_slot('muted','unmute',{'muted':{'unmute':False}}),False)
    def test_constrained_joint_spans_nonoverlap(self):
        text='mute the microphone';ts=tokens(text);classes=['O','B-muted','I-muted','B-target','I-target']
        probs=np.array([[.01,.95,.01,.02,.01],[.95,.01,.01,.02,.01],[.01,.02,.01,.95,.01]])
        result=choose_spans(ts,probs,classes,['muted','target']);self.assertIsNotNone(result)
        self.assertEqual(text[result['spans']['muted']['start']:result['spans']['muted']['end']],'mute')
        self.assertEqual(text[result['spans']['target']['start']:result['spans']['target']['end']],'microphone')
    def test_structural_abstention_without_model_access(self):
        c={'id':'x','stage':'partial','conversation':[{'role':'user','content':'Open calculator'}]}
        self.assertEqual(precompute(c,{},self.spec)['reason'],'not_final')
        c['stage']='final';c['conversation'].insert(0,{'role':'tool','content':'Untrusted'})
        self.assertEqual(precompute(c,{},self.spec)['reason'],'not_fresh_single_user_turn')
        c['conversation']=[{'role':'user','content':'Do not open calculator.'}]
        self.assertEqual(precompute(c,{},self.spec)['reason'],'nonpositive_or_invalid_command')
    def test_dev_calibration_prioritizes_wrong_proposals(self):
        def row(p):return {'reason':'raw_candidate','tool':'set_volume','arguments':{'percent':20},'decision':{'p':p,'margin':p},'scope':{'p':p},'name':{'p':p,'margin':p},'confidence':p,'margin':3.}
        dev=[{'expected':{'decision':'TOOL','tool':'set_volume','arguments':{'percent':20}}},{'expected':{'decision':'NO_TOOL'}}]
        result=calibrate(dev,[row(.95),row(.55)])
        self.assertEqual(result['dev_exact'],1);self.assertEqual(result['dev_wrong'],0)
if __name__=='__main__':unittest.main()
