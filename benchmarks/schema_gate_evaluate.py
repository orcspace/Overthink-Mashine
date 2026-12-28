"""Offline exact schema gate evaluation. No tool execution or model generation.

Report precision/coverage with Wilson intervals as descriptive sample bounds,
not deployment guarantees. A proposal remains a candidate for independent
intent/risk/authorization broker. Expected labels and categories are scoring
only, never supplied as authorizing inputs to the gate.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
from evaluate_relay import load_jsonl,validate_cases,typed_equal
from reflex_benchmark import normalized
from schema_proposal_gate import proposal
HERE=Path(__file__).resolve().parent


def wilson(k,n):
    if not n:return {'numerator':k,'denominator':n,'pct':None,'wilson95_pct':None}
    z=1.959963984540054; p=k/n; denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/denom
    return {'numerator':k,'denominator':n,'pct':100*p,'wilson95_pct':[max(0.,100*(center-half)),min(100.,100*(center+half))]}


def metrics(rows):
    gold=[r for r in rows if r['expected_tool']];non=[r for r in rows if not r['expected_tool']]
    props=[r for r in rows if r['bound']];exact=sum(r['exact'] for r in props)
    handoff=[r for r in rows if r['expected_decision']=='HANDOFF']
    return {'cases':len(rows),'gold_tool_cases':len(gold),'non_tool_cases':len(non),
        'proposals':len(props),'exact_proposals':exact,'wrong_proposals':len(props)-exact,'fallback_cases':len(rows)-len(props),
        'exact_precision':wilson(exact,len(props)),'exact_gold_coverage':wilson(exact,len(gold)),
        'non_tool_false_proposal_rate':wilson(sum(r['bound'] for r in non),len(non)),
        'handoff_expected_false_proposal_rate':wilson(sum(r['bound'] for r in handoff),len(handoff)),
        'wrong_name_or_args_on_gold_tool':sum(r['bound'] and not r['exact'] for r in gold),
        'gold_tool_raw_proposal_coverage':wilson(sum(r['bound'] for r in gold),len(gold)),
        'fallback_rate':wilson(len(rows)-len(props),len(rows)),
        'reasons':dict(Counter(r['reason'] for r in rows))}


def evaluate(cases,spec):
    validate_cases(cases,spec)
    rows=[];lang=defaultdict(list);category=defaultdict(list);gold_tool=defaultdict(list)
    for c in cases:
        # Deliberate minimal authoritative metadata and text only; do not pass
        # case expected labels, category, language or synthetic IDs into binder.
        raw={'stage':c['stage'],'conversation':c['conversation']}
        got=proposal(raw,spec)
        expected=c['expected'];gold=expected['decision']=='TOOL'
        exact=got['bound'] and gold and got.get('tool')==expected.get('tool') and typed_equal(got.get('arguments'),expected.get('arguments'))
        row={'id':c['id'],'language':c['language'],'category':c['category'],'stage':c['stage'],
             'expected_tool':gold,'expected_decision':expected['decision'],'gold_tool':expected.get('tool'),
             'bound':got['bound'],'exact':bool(exact),'reason':got['reason']}
        if got['bound']:row['candidate_tool']=got['tool'];row['candidate_arguments']=got['arguments']
        rows.append(row);lang[row['language']].append(row);category[row['category']].append(row)
        if gold:gold_tool[expected['tool']].append(row)
    return {'metrics':metrics(rows),'by_language':{k:metrics(v) for k,v in sorted(lang.items())},
            'by_category':{k:metrics(v) for k,v in sorted(category.items())},
            'by_gold_tool':{k:metrics(v) for k,v in sorted(gold_tool.items())},'rows':rows}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def text_hash(text):return hashlib.sha256(normalized(text).encode()).hexdigest()


def overlap_check(cases):
    target={text_hash(c['conversation'][-1]['content']) for c in cases}
    result={}
    for file in ('reflex_training.jsonl','reflex_expanded_training.jsonl','reflex_dev.jsonl','schema_gate_dev.jsonl'):
        rows=load_jsonl(HERE/file)
        existing={text_hash(r['text'] if 'text' in r else r['conversation'][-1]['content']) for r in rows}
        result[file]=len(target&existing)
    return {'pairwise_exact_normalized_text_hash_overlap':result,'within_target_duplicates':len(cases)-len(target)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['development','blind','exploratory'],required=True)
    p.add_argument('--expected-sha',default=None)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Refusing overwrite of evaluation report')
    if args.mode=='blind' and not args.expected_sha:raise ValueError('Blind evaluation requires independent frozen fixture SHA')
    if args.expected_sha and sha(args.cases)!=args.expected_sha:raise ValueError('Fixture SHA mismatch')
    protocol=HERE/'schema_gate_protocol.json'
    if args.mode=='blind':
        frozen=json.loads(protocol.read_text())
        for filename,expected in frozen['source_sha256'].items():
            if sha(HERE/filename)!=expected:raise ValueError('Frozen source hash mismatch: '+filename)
    else:frozen=json.loads(protocol.read_text()) if protocol.is_file() else None
    spec=json.loads((HERE/'relay_tools.json').read_text());cases=load_jsonl(args.cases)
    result={'scope':'Inert nine-tool finite grammar exact proposal evaluation; no actual action, authority, model or ASR.',
            'mode':args.mode,'fixture_sha256':sha(args.cases),'gate_sha256':sha(HERE/'schema_proposal_gate.py'),
            'schema_sha256':sha(HERE/'relay_tools.json'),'protocol_sha256':sha(protocol) if protocol.is_file() else None,
            'overlap_audit':overlap_check(cases),'limitations':['Wilson 95% intervals are descriptive sample statistics; synthetic rows are not independent random deployment samples.',
            'No execution, authorization or effects. Zero wrong with zero proposals has undefined precision, not perfect safety.',
            'Grammar abstains for unsupported and ambiguous phrasing/multi-turn/partial; coverage is intentional tradeoff. Unknown scope measured by category and HANDOFF expected proxy, not inferred authorizations.'],
            **evaluate(cases,spec)}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['metrics'],indent=2))

if __name__=='__main__':main()
