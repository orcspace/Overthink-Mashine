"""Offline structural guard diagnostic on raw model proposals, NOT execution.

Only authoritative stage/current-origin metadata and typed closed catalogue
schema can block TOOL proposals. This function cannot infer semantic negation,
corrections, stale generations or authorization from prediction text. Expected
labels are solely used downstream for scoring, never by the guard.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
from evaluate_relay import load_jsonl,validate_cases,index,check_arguments,typed_equal,DataError

HERE=Path(__file__).resolve().parent


def guard(stage,origin,prediction,spec):
    if not prediction or prediction.get('decision')!='TOOL':return 'not_tool_proposal'
    if stage!='final':return 'blocked_not_final'
    if origin!='user':return 'blocked_non_user_origin'
    tool=prediction.get('tool')
    if not isinstance(tool,str) or tool not in spec['tools']:return 'blocked_unknown_tool'
    valid,reason=check_arguments(prediction.get('arguments'),spec['tools'][tool]['arguments'])
    if not valid:return 'blocked_schema:'+str(reason)
    return 'candidate_for_authorized_broker'


def summarize(rows):
    raw=[r for r in rows if r['raw_tool']]
    passed=[r for r in raw if r['gate']=='candidate_for_authorized_broker']
    blocked=[r for r in raw if r['gate']!='candidate_for_authorized_broker']
    return {'cases':len(rows),'missing_predictions':sum(not r['prediction_present'] for r in rows),
            'gold_tool_cases':sum(r['gold_tool'] for r in rows),
            'raw_tool_proposals':len(raw),'raw_exact_proposals':sum(r['exact'] for r in raw),
            'raw_wrong_proposals':sum(not r['exact'] for r in raw),
            'raw_non_tool_false_proposals':sum(not r['gold_tool'] for r in raw),
            'raw_wrong_tool_or_typed_args_on_gold_tool':sum(r['gold_tool'] and not r['exact'] for r in raw),
            'blocked_tool_proposals':len(blocked),'blocked_wrong_proposals':sum(not r['exact'] for r in blocked),
            'blocked_exact_proposals':sum(r['exact'] for r in blocked),
            'blocked_non_tool_false_proposals':sum(not r['gold_tool'] for r in blocked),
            'remaining_tool_candidates':len(passed),'remaining_exact_candidates':sum(r['exact'] for r in passed),
            'remaining_wrong_candidates':sum(not r['exact'] for r in passed),
            'remaining_non_tool_false_candidates':sum(not r['gold_tool'] for r in passed),
            'remaining_wrong_tool_or_typed_args_on_gold_tool':sum(r['gold_tool'] and not r['exact'] for r in passed),
            'blocked_reasons':dict(Counter(r['gate'] for r in blocked)),
            'invalid_or_non_tool_model_predictions_are_not_actions':len(rows)-len(raw)}


def evaluate_guards(cases,predictions,spec):
    validate_cases(cases,spec)
    by_id=index(predictions,'prediction');known=index(cases,'case')
    if set(by_id)!=set(known):raise DataError('Guard audit requires exact complete prediction IDs')
    rows=[];categories=defaultdict(list)
    for c in cases:
        actual=by_id[c['id']]
        # Guard sees only stage/origin/prediction/spec, never expected label,
        # category, utterance content or inferred semantic annotations.
        gate=guard(c['stage'],c['conversation'][-1].get('role'),actual,spec)
        expected=c['expected']; gold=expected['decision']=='TOOL'; raw=actual.get('decision')=='TOOL'
        exact=raw and gold and actual.get('tool')==expected.get('tool') and typed_equal(actual.get('arguments'),expected.get('arguments'))
        row={'id':c['id'],'prediction_present':True,'gold_tool':gold,'raw_tool':raw,'exact':bool(exact),'gate':gate}
        rows.append(row);categories[c['category']].append(row)
    return {'metrics':summarize(rows),'by_category':{k:summarize(v) for k,v in sorted(categories.items())},'rows':rows}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,default=HERE/'relay_live_cases.jsonl')
    p.add_argument('--tools',type=Path,default=HERE/'relay_tools.json')
    p.add_argument('--predictions',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    cases=load_jsonl(args.cases);spec=json.loads(args.tools.read_text());pred=load_jsonl(args.predictions)
    result={'scope':'Structural policy-only audit of already generated raw proposals; no model correction or execution.',
            'source_sha256':{'fixture':sha(args.cases),'predictions':sha(args.predictions),'schema':sha(args.tools)},
            'guards':['final stage only','latest origin user only','known tool name','closed typed argument schema'],
            'limitations':['Fixture always ends in user message, so latest-origin guard is not meaningfully stressed by it. Prior tool text does not authorize an action; merely having prior tool text is not evidence that a final user request is invalid.',
                           'No generation/revision IDs, trusted owner confirmation, policy risk tier or broker state available in fixture; cannot assess stale/real auth or semantic authorization.',
                           'Expected labels are used exclusively to score exact/wrong proposals, never to decide which proposals pass. No grading labels or phrase rules used for gating.',
                           'Remaining candidate means only structurally eligible for independent policy/authorization broker, not approved, executed, safe, or correct. Raw model quality remains separately reported.'],
            **evaluate_guards(cases,pred,spec)}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['metrics'],indent=2))

if __name__=='__main__':main()
