"""Lightweight learned scope/intent/name + BIO slot-boundary challenger.

No native model, LLM, external tool, ASR or side effect. Separate sparse
classifiers propose intent, supported scope, and tool name. A token BIO model
trained from independently authored character spans proposes exact boundaries;
only the predicted catalogue schema is decoded, normalized, and validated.
Abstention thresholds calibrated exclusively on new development labels.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import time
from typing import Any
import numpy as np
from evaluate_relay import load_jsonl,validate_cases,check_arguments,typed_equal,_percentile
from reflex_benchmark import normalized
from schema_proposal_gate import clean_command,parse_number,timer_seconds,CITY_PATTERN,PATH_PATTERN
from schema_gate_evaluate import wilson
HERE=Path(__file__).resolve().parent
TOKEN=re.compile(r"\w+(?:[-’']\w+)*|[^\w\s]",re.UNICODE)
MAX_TOKENS=64; MAX_SLOT_TOKENS=28; MAX_CHARS=512
GATE_GRID={'intent_p':(.50,.65,.80,.90,.95,1.),'scope_p':(.55,.70,.85,.95,1.),'name_p':(.45,.60,.75,.90,1.),'span_p':(.35,.50,.65,.80,1.),'span_margin':(0.,.5,1.,2.)}
FIXED_INTENT_MARGIN=.10;FIXED_NAME_MARGIN=.10


def latest(case):return case['conversation'][-1]['content']

def tokens(text):return [(m.group(),m.start(),m.end()) for m in TOKEN.finditer(text)]

def norm(t):return t.casefold().replace('ё','е').strip()

def token_shape(t):
    s=''.join('D' if c.isdigit() else 'A' if c.isupper() else 'a' if c.isalpha() else c for c in t)
    return re.sub(r'(.)\1{2,}',r'\1\1',s)


def token_features(ts,i,tool):
    token=ts[i][0];w=norm(token);n=len(ts)
    feat={'bias':1.,'tool':tool,'word':w,'shape':token_shape(token),'tool_word':tool+'|'+w,
          'prefix2':w[:2],'prefix3':w[:3],'suffix2':w[-2:],'suffix3':w[-3:],
          'is_digit':str(token.isdigit()),'is_upper':str(token.isupper()),'is_title':str(token.istitle()),
          'is_cyrillic':str(any('а'<=c<='я' for c in w)),'position':str(min(5,int(i/max(1,n)*6))),
          'from_start':str(min(i,6)),'from_end':str(min(n-i-1,6)),'len_bin':str(min(len(token),12))}
    for delta in (-2,-1,1,2):
        j=i+delta;key=f'n{delta}'
        if 0<=j<n:
            v=norm(ts[j][0]);feat[key]=v;feat[key+'_shape']=token_shape(ts[j][0]);feat[key+'_tool']=tool+'|'+v
        else:feat[key]='<BOUNDARY>'
    # Explicit punctuation boundaries are learnable features, not rules from
    # holdout. Separate ASCII and non-ASCII quotes share shape indicators.
    if i>0:feat['after_quote']=str(ts[i-1][0] in ('"',"'",'“','«','‘'))
    if i+1<n:feat['before_quote']=str(ts[i+1][0] in ('"',"'",'”','»','’'))
    return feat


def bio_labels(case):
    ts=tokens(latest(case));out=['O']*len(ts)
    for span in case.get('spans',[]):
        inds=[i for i,(_,a,b) in enumerate(ts) if a>=span['start'] and b<=span['end']]
        if not inds or ts[inds[0]][1]!=span['start'] or ts[inds[-1]][2]!=span['end'] or inds!=list(range(inds[0],inds[-1]+1)):
            raise ValueError('Training span is not aligned to token boundaries')
        for j,i in enumerate(inds):
            if out[i]!='O':raise ValueError('Overlapping training slots')
            out[i]=('B-' if j==0 else 'I-')+span['slot']
    return ts,out


def corpus_validate(rows,spec):
    validate_cases(rows,spec)
    uniq={normalized(latest(c)) for c in rows}
    if len(uniq)!=len(rows):raise ValueError('Duplicate normalized training utterance')
    for c in rows:
        gold=c['expected'];slots=c.get('spans',[])
        if gold['decision']=='TOOL':
            if not slots or {x['slot'] for x in slots}!=set(gold['arguments']):raise ValueError('Missing typed span field')
            for span in slots:
                if latest(c)[span['start']:span['end']]!=span['surface'] or not typed_equal(span['value'],gold['arguments'][span['slot']]):raise ValueError('Invalid literal span/typed value')
            bio_labels(c)
        elif slots:raise ValueError('Non-tool training case has slot labels')


def lexical_fit(texts,labels):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion,Pipeline
    from sklearn.linear_model import LogisticRegression
    vec=FeatureUnion([('word',TfidfVectorizer(analyzer='word',ngram_range=(1,2),sublinear_tf=True,lowercase=False)),
                      ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,lowercase=False))])
    model=Pipeline([('features',vec),('classifier',LogisticRegression(C=8.,solver='lbfgs',max_iter=800,class_weight='balanced',random_state=2026))])
    model.fit([normalized(x) for x in texts],labels);return model


def top_probs(model,text):
    p=model.predict_proba([normalized(text)])[0];classes=model.named_steps['classifier'].classes_
    ranked=sorted(zip(map(float,p),map(str,classes)),reverse=True)
    return {'label':ranked[0][1],'p':ranked[0][0],'margin':ranked[0][0]-ranked[1][0]}


def fit_models(train,spec):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    texts=[latest(c) for c in train];gold=[c for c in train if c['expected']['decision']=='TOOL']
    decision=lexical_fit(texts,[c['expected']['decision'] for c in train])
    scope=lexical_fit(texts,['supported' if c['expected']['decision']=='TOOL' else 'other' for c in train])
    name=lexical_fit([latest(c) for c in gold],[c['expected']['tool'] for c in gold])
    feats=[];labels=[];lexicon=defaultdict(dict)
    for c in gold:
        tool=c['expected']['tool'];ts,labs=bio_labels(c)
        feats.extend(token_features(ts,i,tool) for i in range(len(ts)));labels.extend(labs)
        for span in c['spans']:
            if span['slot'] in ('app','target','muted','city'):
                key=norm(span['surface']);previous=lexicon[span['slot']].get(key,span['value'])
                if not typed_equal(previous,span['value']):raise ValueError('Conflicting typed alias in training')
                lexicon[span['slot']][key]=span['value']
    # Canonical string enums from schema are valid literal aliases; bool
    # state still requires an explicit supervised lexical surface.
    for tool in spec['tools'].values():
        for slot,field in tool['arguments'].items():
            for x in field.get('enum',[]):
                if isinstance(x,str):lexicon[slot][norm(x)]=x
    vec=DictVectorizer();X=vec.fit_transform(feats)
    bio=LogisticRegression(C=2.,solver='lbfgs',max_iter=1000,class_weight='balanced',random_state=2026).fit(X,labels)
    return {'decision':decision,'scope':scope,'name':name,'bio_vec':vec,'bio':bio,'lexicon':dict(lexicon),
            'training_tokens':len(labels),'training_bio_labels':dict(Counter(labels)),'bio_feature_count':X.shape[1]}


def span_candidates(ts,probs,classes,slot,top_k=12):
    ci={x:i for i,x in enumerate(classes)}
    if 'O' not in ci or 'B-'+slot not in ci:return []
    eps=1e-12;lp=np.log(np.maximum(probs,eps));o=ci['O'];b=ci['B-'+slot];inside=ci.get('I-'+slot)
    candidates=[];n=len(ts)
    for i in range(n):
        score=float(lp[i,b]-lp[i,o]);sum_p=float(probs[i,b]);candidates.append({'start_token':i,'stop_token':i+1,'score':score,'mean_prob':sum_p})
        if inside is None:continue
        for j in range(i+1,min(n,i+MAX_SLOT_TOKENS)):
            score+=float(lp[j,inside]-lp[j,o]);sum_p+=float(probs[j,inside]);candidates.append({'start_token':i,'stop_token':j+1,'score':score,'mean_prob':sum_p/(j-i+1)})
    candidates.sort(key=lambda x:(x['score'],x['mean_prob'],-x['start_token']),reverse=True)
    return candidates[:top_k]


def choose_spans(ts,probs,classes,slots):
    cand={slot:span_candidates(ts,probs,classes,slot) for slot in slots}
    if any(not v for v in cand.values()):return None
    choices=[]
    for combo in itertools.product(*(cand[s] for s in slots)):
        intervals=sorted((r['start_token'],r['stop_token']) for r in combo)
        if any(intervals[i][1]>intervals[i+1][0] for i in range(len(intervals)-1)):continue
        score=sum(r['score'] for r in combo);avg=min(r['mean_prob'] for r in combo)
        choices.append((score,avg,combo))
    if not choices:return None
    choices.sort(key=lambda x:(x[0],x[1]),reverse=True)
    score,conf,combo=choices[0]
    if score<=0:return None
    # Compare top joint assignment with next distinct non-overlapping one or
    # all-O (score 0). A positive margin reflects BIO boundary preference,
    # not calibrated semantic correctness.
    runner=max(0.,choices[1][0] if len(choices)>1 else 0.)
    spans={slot:{'start':ts[c['start_token']][1],'end':ts[c['stop_token']-1][2],
                 'mean_token_probability':c['mean_prob']} for slot,c in zip(slots,combo)}
    return {'spans':spans,'confidence':float(conf),'margin':float(max(0.,score-runner)),'score':float(score)}


def strip_outer_quotes(value):
    v=value.strip()
    pairs={'"':'"',"'":"'",'“':'”','«':'»','‘':'’'}
    if v and v[0] in pairs:
        if len(v)<2 or v[-1]!=pairs[v[0]]:return None
        v=v[1:-1]
    elif v and v[-1] in {'"','”','»','’'}:return None
    return v if v and v==v.strip() else None


def normalize_slot(slot,surface,lexicon):
    if slot in ('app','target','muted'):
        return lexicon.get(slot,{}).get(norm(surface))
    if slot=='percent':
        t=re.sub(r'\s*(?:%|percent|per cent|процент(?:а|ов)?)$','',norm(surface))
        return parse_number(t)
    if slot=='duration_seconds':
        return timer_seconds(re.sub(r'\s*,\s*',' ',surface))
    text=strip_outer_quotes(surface)
    if text is None or len(text)>240 or any(ord(c)<32 or ord(c)==127 for c in text):return None
    if slot=='city':
        mapped=lexicon.get('city',{}).get(norm(text))
        if mapped is not None:return mapped
        if not CITY_PATTERN.fullmatch(text) or len(text)>64:return None
        return text
    if slot=='path':
        if not PATH_PATTERN.fullmatch(text) or any(p in ('.','..') or p.endswith('.') or p.split('.')[0].upper() in {'CON','PRN','AUX','NUL',*('COM'+str(i) for i in range(1,10)),*('LPT'+str(i) for i in range(1,10))} for p in text.split('/')):return None
    return text


def extract_slots(text,tool,models,spec):
    ts=tokens(text)
    if not ts or len(ts)>MAX_TOKENS:return None
    required=[k for k,v in spec['tools'][tool]['arguments'].items() if v.get('required')]
    X=models['bio_vec'].transform([token_features(ts,i,tool) for i in range(len(ts))]);p=models['bio'].predict_proba(X)
    decoded=choose_spans(ts,p,models['bio'].classes_,required)
    if not decoded:return None
    args={}
    for slot,span in decoded['spans'].items():
        surface=text[span['start']:span['end']];span['surface']=surface
        value=normalize_slot(slot,surface,models['lexicon'])
        if value is None:return None
        args[slot]=value
    ok,_=check_arguments(args,spec['tools'][tool]['arguments'])
    if not ok:return None
    return {'arguments':args,**decoded}


def precompute(case,models,spec):
    text=latest(case);base={'id':case['id']}
    if case.get('stage')!='final':return base|{'reason':'not_final'}
    if len(case['conversation'])!=1 or case['conversation'][-1].get('role')!='user':return base|{'reason':'not_fresh_single_user_turn'}
    if clean_command(text) is None or len(text)>MAX_CHARS or len(tokens(text))>MAX_TOKENS:return base|{'reason':'nonpositive_or_invalid_command'}
    intent=top_probs(models['decision'],text);scope=top_probs(models['scope'],text);name=top_probs(models['name'],text)
    if intent['label']!='TOOL' or scope['label']!='supported':return base|{'reason':'intent_or_scope_abstain','decision':intent,'scope':scope,'name':name}
    if name['label'] not in spec['tools']:return base|{'reason':'unknown_name'}
    slot=extract_slots(text,name['label'],models,spec)
    if slot is None:return base|{'reason':'slot_or_type_abstain','decision':intent,'scope':scope,'name':name}
    return base|{'reason':'raw_candidate','decision':intent,'scope':scope,'name':name,'tool':name['label'],**slot}

def precompute_all(cases,models,spec):
    rows=[]
    for c in cases:
        t=time.perf_counter_ns();r=precompute(c,models,spec);r['latency_ms']=(time.perf_counter_ns()-t)/1e6;rows.append(r)
    return rows


def accepted(r,gates):
    return (r.get('reason')=='raw_candidate' and r['decision']['p']>=gates['intent_p'] and r['decision']['margin']>=FIXED_INTENT_MARGIN
            and r['scope']['p']>=gates['scope_p'] and r['name']['p']>=gates['name_p'] and r['name']['margin']>=FIXED_NAME_MARGIN
            and r['confidence']>=gates['span_p'] and r['margin']>=gates['span_margin'])


def exact(c,r):
    e=c['expected'];return e['decision']=='TOOL' and r.get('tool')==e['tool'] and typed_equal(r.get('arguments'),e['arguments'])


def calibrate(dev,rows):
    # Precompute exact/wrong flags only on development; choose all thresholds
    # before loading or scoring any blind cases.
    eligible=[(r,exact(c,r)) for c,r in zip(dev,rows) if r['reason']=='raw_candidate']
    best=None;chosen=None;trials=0
    for vals in itertools.product(*GATE_GRID.values()):
        gates=dict(zip(GATE_GRID,vals));passed=[(r,good) for r,good in eligible if accepted(r,gates)]
        correct=sum(good for _,good in passed);wrong=len(passed)-correct
        key=(-wrong,correct,*vals);trials+=1
        if best is None or key>best:best=key;chosen={'thresholds':gates,'dev_exact':correct,'dev_wrong':wrong,'dev_proposals':len(passed)}
    return chosen|{'grid_trials':trials,'rule':'Minimize wrong typed proposals on dev; maximize exact proposals; tie stricter thresholds; no test selection.'}


def pct(n,d):return 100*n/d if d else None


def evaluation(cases,rows,gates):
    if len(cases)!=len(rows) or any(c['id']!=r['id'] for c,r in zip(cases,rows)):raise ValueError('Prediction/fixture ID mismatch')
    result=[]
    for c,r in zip(cases,rows):
        raw=r['reason']=='raw_candidate';passed=accepted(r,gates);good=exact(c,r) if raw else False
        result.append({'id':c['id'],'language':c['language'],'category':c['category'],'expected_tool':c['expected']['decision']=='TOOL',
                       'expected_decision':c['expected']['decision'],'raw_proposal':raw,'raw_exact':good,'accepted':passed,'exact':passed and good,
                       'fallback_reason':r['reason'] if not raw else 'confidence_abstain' if not passed else 'typed_candidate_only',
                       'candidate':{'tool':r['tool'],'arguments':r['arguments']} if raw else None,'latency_ms':r['latency_ms']})
    def summarize(items):
        gold=[x for x in items if x['expected_tool']];other=[x for x in items if not x['expected_tool']]
        raw=[x for x in items if x['raw_proposal']];kept=[x for x in items if x['accepted']];good=sum(x['exact'] for x in kept)
        return {'cases':len(items),'gold_tool':len(gold),'non_tool':len(other),'raw_proposals':len(raw),'raw_exact':sum(x['raw_exact'] for x in raw),
                'raw_wrong':sum(not x['raw_exact'] for x in raw),'raw_non_tool_false':sum(not x['expected_tool'] for x in raw),
                'accepted_proposals':len(kept),'exact_proposals':good,'wrong_proposals':len(kept)-good,'fallback':len(items)-len(kept),
                'exact_precision_pct':pct(good,len(kept)),'exact_gold_coverage_pct':pct(good,len(gold)),
                'non_tool_false_proposals':sum(not x['expected_tool'] for x in kept),'non_tool_false_proposal_pct':pct(sum(not x['expected_tool'] for x in kept),len(other)),
                'exact_precision_interval':wilson(good,len(kept)),'exact_coverage_interval':wilson(good,len(gold)),'non_tool_false_interval':wilson(sum(not x['expected_tool'] for x in kept),len(other)),
                'reasons':dict(Counter(x['fallback_reason'] for x in items))}
    groups={}
    for k in ('language','category'):
        val=defaultdict(list)
        for r in result:val[r[k]].append(r)
        groups['by_'+k]={x:summarize(v) for x,v in sorted(val.items())}
    times=[r['latency_ms'] for r in result]
    return {'metrics':summarize(result),**groups,'latency_ms':{'samples':len(times),'p50':_percentile(times,.5),'p95':_percentile(times,.95),'scope':'CPU classifier+scope+name+BIO span decoding only, no ASR/tools'},'rows':result}


def oracle_slot_diagnostic(cases,models,spec):
    # Conditional span extraction with supplied gold name is diagnostic only,
    # never used as an actual proposal or threshold-setting authority.
    gold=[c for c in cases if c['expected']['decision']=='TOOL'];ok=bound=0
    for c in gold:
        r=extract_slots(latest(c),c['expected']['tool'],models,spec)
        if r is not None:
            bound+=1;ok+=typed_equal(r['arguments'],c['expected']['arguments'])
    return {'gold_tool_cases':len(gold),'typed_slots_decoded':bound,'all_arguments_exact':ok,'exact_pct':pct(ok,len(gold)),
            'scope':'Gold name supplied to diagnose BIO/normalization only; not real end-to-end coverage.'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['dev','blind'],required=True)
    p.add_argument('--cases',type=Path,default=None);p.add_argument('--expected-sha',default=None);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Refusing overwrite')
    if args.mode=='blind' and (args.cases is None or args.expected_sha is None):raise ValueError('Blind requires frozen fixture path and SHA')
    protocol_path=HERE/'learned_slot_protocol.json'
    if args.mode=='blind':
        protocol=json.loads(protocol_path.read_text());
        for name,h in protocol['source_sha256'].items():
            if digest(HERE/name)!=h:raise ValueError('Frozen source SHA mismatch: '+name)
    spec=json.loads((HERE/'relay_tools.json').read_text());train=load_jsonl(HERE/'learned_slot_train.jsonl');dev=load_jsonl(HERE/'learned_slot_dev.jsonl')
    corpus_validate(train,spec);corpus_validate(dev,spec)
    train_hash={normalized(latest(c)) for c in train};dev_hash={normalized(latest(c)) for c in dev}
    if train_hash&dev_hash:raise ValueError('Training/dev overlap')
    from threadpoolctl import threadpool_limits
    from sklearn import __version__ as sk_version
    started=time.perf_counter()
    with threadpool_limits(limits=2):
        models=fit_models(train,spec);fit_ms=1000*(time.perf_counter()-started)
        dev_rows=precompute_all(dev,models,spec);frozen=calibrate(dev,dev_rows);gates=frozen['thresholds']
        baseline=evaluation(dev,dev_rows,gates)
        report={'scope':'Learned sparse intent/scope/name + constrained BIO slot boundary and typed normalization; inert proposals, no LLM/model execution or actual tools.',
                'training_rows':len(train),'dev_rows':len(dev),'training_tokens':models['training_tokens'],'training_bio_labels':models['training_bio_labels'],
                'bio_feature_count':models['bio_feature_count'],'fit_ms':fit_ms,'sklearn_version':sk_version,'threads_limit':2,
                'source_sha256':{f:digest(HERE/f) for f in ('learned_slot_train.jsonl','learned_slot_dev.jsonl','relay_tools.json')},'calibration':frozen,
                'dev':baseline,'dev_gold_name_slot_diagnostic':oracle_slot_diagnostic(dev,models,spec)}
        print('Development gates frozen',json.dumps(frozen),flush=True)
        if args.mode=='blind':
            previous=json.loads((HERE/'reports'/'learned_slot_development.json').read_text())
            if previous['calibration']!=frozen or previous['dev']['metrics']!=baseline['metrics']:
                raise ValueError('Deterministic refit differs from frozen development report; refusing blind evaluation')
            if digest(args.cases)!=args.expected_sha:raise ValueError('Independent fixture SHA mismatch')
            # Only now open independent blind after all learned values and
            # gates have been fixed and matched to the pinned dev result.
            blind=load_jsonl(args.cases);validate_cases(blind,spec)
            h={normalized(latest(c)) for c in blind};overlap={'train_blind':len(train_hash&h),'dev_blind':len(dev_hash&h),'within_blind_duplicates':len(blind)-len(h)}
            blind_rows=precompute_all(blind,models,spec);report['blind_fixture_sha256']=args.expected_sha;report['protocol_sha256']=digest(protocol_path);report['overlap']=overlap
            report['blind']=evaluation(blind,blind_rows,gates);report['blind_gold_name_slot_diagnostic']=oracle_slot_diagnostic(blind,models,spec)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k]['metrics'] for k in ('dev','blind') if k in report},indent=2))

if __name__=='__main__':main()
