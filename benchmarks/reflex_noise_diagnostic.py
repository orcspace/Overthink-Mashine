"""Supplemental paired robustness stress diagnostic (NOT independent heldout).

The same 98 source utterances are deterministically perturbed with fillers,
code-switch prefixes and a synthetic one-character omission. Intent labels are
inherited as intended semantics; not every corrupted transcript is necessarily
unambiguously interpretable. Model fitting and threshold selection use only the
unchanged training and development sets. Never executes any tool.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from evaluate_relay import load_jsonl,validate_cases
from reflex_calibration import validate_split,choose_tool_threshold,timed_lexical,apply_policy,summarize,digest
from reflex_benchmark import fit
from reflex_joint_gate import joint

HERE=Path(__file__).resolve().parent
MODES=('clean','filler','mixed_prefix','char_omission')


def perturb(text,language,mode):
    if mode=='clean':return text
    if mode=='filler':return ('Um, well, ' if language=='en' else 'Эм, ну, ')+text
    if mode=='mixed_prefix':return ('Слушай, ' if language=='en' else 'Okay, ')+text
    if mode=='char_omission':
        # Choose first longest word consisting exclusively of letters, minimum
        # length 5, and remove its middle character. No numbers/symbols changed.
        words=[m for m in re.finditer(r'[^\W\d_]{5,}',text,flags=re.UNICODE)]
        if not words:return text
        w=max(words,key=lambda m:len(m.group())); index=w.start()+len(w.group())//2
        return text[:index]+text[index+1:]
    raise ValueError('Unknown perturbation')


def variant(case,mode):
    result=dict(case)
    conversation=[dict(m) for m in case['conversation']]
    conversation[-1]['content']=perturb(conversation[-1]['content'],case['language'],mode)
    result['conversation']=conversation
    return result


def run(training,dev,cases,spec):
    model=fit(training)
    ds=timed_lexical(model,dev)
    threshold=choose_tool_threshold(ds)
    reports={}; original=None
    for mode in MODES:
        altered=[variant(c,mode) for c in cases]
        scores=timed_lexical(model,altered)
        rows=[apply_policy(r,threshold['tool_prob'],threshold['tool_margin']) for r in scores]
        if original is None:original=rows
        fp=[r for r in rows if r['expected']!='TOOL' and r['decision']=='TOOL']
        typed=joint(altered,rows,spec)
        reports[mode]={**summarize(rows),
            "joint_unchanged_four_grammar_gate":{k:v for k,v in typed.items() if k!="rows"},
            'changed_input_count':sum(c['conversation'][-1]['content']!=a['conversation'][-1]['content'] for c,a in zip(cases,altered)),
            'changed_decisions_from_clean':sum(a['decision']!=b['decision'] for a,b in zip(original,rows)),
            'new_false_positive_ids':[r['id'] for r,p in zip(rows,original) if r['expected']!='TOOL' and r['decision']=='TOOL' and p['decision']!='TOOL'],
            'false_positive_ids':[r['id'] for r in fp]}
    return {'calibration':threshold,'variants':reports}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    files=[HERE/f for f in ('reflex_training.jsonl','reflex_dev.jsonl','relay_live_cases.jsonl')]
    training,dev,test=(load_jsonl(f) for f in files)
    spec=json.loads((HERE/'relay_tools.json').read_text())
    validate_cases(dev,spec);validate_cases(test,spec); validate_split(training,dev,test)
    result={'scope':'Lexical decision-only paired synthetic stress perturbations of the existing heldout set, not independent additional cases.',
            'training_rows':len(training),'development_rows':len(dev),'source_heldout_rows':len(test),
            'source_sha256':{x.name:digest(x) for x in files},
            'limitations':['No real microphone, audio, ASR, generated arguments or actions; existing binder is finite grammar, not a generative model.',
                           'Perturbations inherit intended meaning; char omission can create ambiguities. Accuracy measures intended-label retention, and abstention is desirable when uncertain.',
                           'Paired results cannot be counted as 392 independently authored cases; not used for training, calibration or architecture threshold selection.'],
           **run(training,dev,test,spec)}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{**v['metrics'],'changed_inputs':v['changed_input_count'],'new_fp':len(v['new_false_positive_ids'])} for k,v in result['variants'].items()},indent=2))

if __name__=='__main__':main()
