"""Nine-label tool retrieval head and inert candidate binder, no tool execution.

Tool labels are separately assigned to the 60 TOOL training utterances only.
Development expected tool names select probability/margin thresholds. Heldout
names and arguments are used only after fit/calibration is complete.
"""
from __future__ import annotations
from pathlib import Path
from evaluate_relay import load_jsonl
from reflex_calibration import TOOL_PROBS,TOOL_MARGINS
from reflex_argument_binder import bind,SUPPORTED

HERE=Path(__file__).resolve().parent


def load_tool_labels(training,spec,path=HERE/'reflex_tool_training_labels.jsonl'):
    rows=load_jsonl(path)
    labels={r['id']:r['tool'] for r in rows}
    expected={r['id'] for r in training if r['decision']=='TOOL'}
    if set(labels)!=expected or len(labels)!=len(rows) or any(t not in spec['tools'] for t in labels.values()):
        raise ValueError('Tool labels must exactly cover unique training TOOL rows')
    if set(labels.values())!=set(spec['tools']):raise ValueError('All fixture catalogue tools need training examples')
    return labels


def fit_head(features,training,labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    indices=[i for i,r in enumerate(training) if r['id'] in labels]
    head=Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(
        C=1.,solver='lbfgs',max_iter=1000,class_weight='balanced',random_state=2026))])
    head.fit(features[indices],[labels[training[i]['id']] for i in indices])
    return head


def candidates(head,features,cases):
    classes=head.named_steps['classifier'].classes_
    probs=head.predict_proba(features)
    result=[]
    for c,prob in zip(cases,probs):
        ranked=sorted(zip(map(float,prob),map(str,classes)),reverse=True)
        result.append({'id':c['id'],'candidate_tool':ranked[0][1],
                       'probability':ranked[0][0],'margin':ranked[0][0]-ranked[1][0]})
    return result


def accepted(candidate,p,m):
    return candidate['probability']>=p and candidate['margin']>=m


def choose_threshold(dev,candidates):
    # Tool retrieval confidence calibrated on all gold TOOL examples in dev,
    # independently of the decision-only classifier. No test rows consulted.
    pairs=[(c,r) for c,r in zip(dev,candidates) if c['expected']['decision']=='TOOL']
    if not pairs:raise ValueError('Development split needs gold TOOL cases')
    search=[]
    for p in TOOL_PROBS:
        for m in TOOL_MARGINS:
            kept=[(c,r) for c,r in pairs if accepted(r,p,m)]
            good=sum(r['candidate_tool']==c['expected']['tool'] for c,r in kept)
            wrong=len(kept)-good
            search.append(((-wrong,good,p,m),p,m,good,wrong))
    _,p,m,good,wrong=max(search)
    return {'tool_prob':p,'tool_margin':m,'dev_gold_tool_cases':len(pairs),
            'dev_accepted_correct':good,'dev_accepted_wrong':wrong,'grid':len(search),
            'criterion':'Minimize wrong accepted tool names on dev gold TOOL; maximize correct; tie stricter gates.'}


def pct(n,d):return 100*n/d if d else None


def evaluate(cases,rows,decision_rows,threshold,spec):
    if not (len(cases)==len(rows)==len(decision_rows)) or any(c['id']!=r['id'] or c['id']!=d['id'] for c,r,d in zip(cases,rows,decision_rows)):
        raise ValueError('Tool/decision candidate IDs must exactly match cases in order')
    p,m=threshold['tool_prob'],threshold['tool_margin']
    gold=[(c,r) for c,r in zip(cases,rows) if c['expected']['decision']=='TOOL']
    good=sum(r['candidate_tool']==c['expected']['tool'] for c,r in gold)
    accepted_gold=[(c,r) for c,r in gold if accepted(r,p,m)]
    accepted_good=sum(r['candidate_tool']==c['expected']['tool'] for c,r in accepted_gold)
    joint=[]; bound=[]
    for c,r,d in zip(cases,rows,decision_rows):
        if d['decision']!='TOOL' or not accepted(r,p,m):continue
        exact=(c['expected']['decision']=='TOOL' and r['candidate_tool']==c['expected']['tool'])
        joint.append(exact)
        # Candidate must be the retrieved name: no trying other grammars as
        # an oracle after the classifier has picked the wrong tool.
        if r['candidate_tool'] in SUPPORTED:
            v=bind(c,'TOOL',r['candidate_tool'],spec)
            if v['bound']:
                bound.append(exact and v.get('arguments')==c['expected']['arguments'])
    return {'cases':len(cases),'gold_tool_cases':len(gold),'gold_tool_raw_name_correct':good,
            'gold_tool_raw_name_accuracy_pct':pct(good,len(gold)),
            'gold_tool_accepted_names':len(accepted_gold),'gold_tool_accepted_name_correct':accepted_good,
            'gold_tool_accepted_precision_pct':pct(accepted_good,len(accepted_gold)),
            'gold_tool_accepted_recall_pct':pct(accepted_good,len(gold)),
            'decision_and_tool_name_proposals':len(joint),'decision_and_name_exact':sum(joint),
            'decision_and_name_precision_pct':pct(sum(joint),len(joint)),
            'decision_and_name_gold_coverage_pct':pct(sum(joint),len(gold)),
            'decision_and_name_fallback_cases':len(cases)-len(joint),
            'decision_and_name_wrong_proposals':len(joint)-sum(joint),
            'typed_candidate_binder_proposals':len(bound),'typed_candidate_binder_exact':sum(bound),
            'typed_candidate_binder_wrong':len(bound)-sum(bound),
            'typed_candidate_binder_precision_pct':pct(sum(bound),len(bound)),
            'typed_candidate_binder_gold_coverage_pct':pct(sum(bound),len(gold)),
            'typed_candidate_binder_fallback_cases':len(cases)-len(bound)}
