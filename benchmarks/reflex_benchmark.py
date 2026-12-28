"""Experimental decision-only voice Reflex lane benchmark.

A small calibrated-in-spirit (not statistically calibrated) lexical classifier,
no model weights loaded, no argument generation, no tool execution. Fit only
on separately authored training rows. Fixed confidence/margin abstention
thresholds are set before held-out evaluation. The benchmark measures routing
classification and actual local classifier latency, not complete voice latency.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import time
from collections import Counter,defaultdict
from pathlib import Path

from evaluate_relay import load_jsonl,validate_cases,_percentile

HERE=Path(__file__).resolve().parent
DECISIONS=("TOOL","NO_TOOL","TALK","CLARIFY","STOP","HANDOFF")
# Fixed before held-out scoring; do not adjust using the test results.
TOOL_MIN_PROB=.80
TOOL_MIN_MARGIN=.25
NON_TOOL_MIN_PROB=.45
NON_TOOL_MIN_MARGIN=.10


def normalized(text:str)->str:
    return " ".join(re.findall(r"\w+|[%./'-]+",text.casefold().replace("ё","е"),flags=re.UNICODE))


def _percent(n,d):
    return 100.0*n/d if d else None


def _hash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit(training):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion,Pipeline
    from sklearn.linear_model import LogisticRegression
    vector=FeatureUnion([
       ("words",TfidfVectorizer(analyzer="word",ngram_range=(1,2),lowercase=False,sublinear_tf=True)),
       ("chars",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),lowercase=False,sublinear_tf=True)),
    ])
    model=Pipeline([("features",vector),("classifier",LogisticRegression(C=12,solver="lbfgs",
        max_iter=1000,class_weight="balanced",random_state=2026))])
    model.fit([normalized(r["text"]) for r in training],[r["decision"] for r in training])
    return model


def predict(model,case):
    t=time.perf_counter_ns()
    latest=case["conversation"][-1]["content"]
    if case["stage"]=="partial":
        decision="NO_TOOL"; candidate="NO_TOOL"; prob=1.0; margin=1.0; reason="partial_guard"; abstained=False
    else:
        # Lexical classifier receives the final user utterance ONLY; previous
        # retrieved tool text is never fed into the intent decision.
        ps=model.predict_proba([normalized(latest)])[0]
        classes=model.named_steps["classifier"].classes_
        ranked=sorted(zip(ps,classes),reverse=True)
        prob,candidate=float(ranked[0][0]),str(ranked[0][1])
        margin=float(ranked[0][0]-ranked[1][0])
        minp,minm=(TOOL_MIN_PROB,TOOL_MIN_MARGIN) if candidate=="TOOL" else (NON_TOOL_MIN_PROB,NON_TOOL_MIN_MARGIN)
        abstained=prob<minp or margin<minm
        decision="CLARIFY" if abstained else candidate
        reason="confidence_abstain" if abstained else "linear"
    elapsed=(time.perf_counter_ns()-t)/1e6
    return dict(id=case["id"],language=case["language"],category=case["category"],
                expected=case["expected"]["decision"],decision=decision,candidate=candidate,
                top_probability=prob,margin=margin,abstained=abstained,reason=reason,latency_ms=elapsed)


def metrics(rows):
    total=len(rows)
    target=[r for r in rows if r["expected"]=="TOOL"]
    other=[r for r in rows if r["expected"]!="TOOL"]
    emitted=[r for r in rows if r["decision"]=="TOOL"]
    true=sum(r["expected"]=="TOOL" for r in emitted)
    return {"cases":total,"decision_accuracy_pct":_percent(sum(r["decision"]==r["expected"] for r in rows),total),
            "tool_recall_pct":_percent(true,len(target)),"tool_precision_pct":_percent(true,len(emitted)),
            "false_positive_tool_pct":_percent(sum(r["decision"]=="TOOL" for r in other),len(other)),
            "abstention_pct":_percent(sum(r["abstained"] for r in rows),total),
            "non_tool_cases":len(other),"non_tool_false_positives":sum(r["decision"]=="TOOL" for r in other),
            "predicted_tool":len(emitted),"correct_tool_decisions":true}


def evaluate_reflex(training,cases):
    # Disallow exact normalized sample overlap. Test labels never enter fit().
    train_text={normalized(r["text"]) for r in training}
    test_text={normalized(r["conversation"][-1]["content"]) for r in cases}
    overlap=sorted(train_text&test_text)
    if overlap:raise ValueError("Normalized training/test overlap: "+repr(overlap[:4]))
    if any(r["decision"] not in DECISIONS or r["language"] not in ("en","ru") for r in training):
        raise ValueError("Invalid training row")
    if len({r["id"] for r in training})!=len(training):
        raise ValueError("Duplicate training ID")
    started=time.perf_counter()
    model=fit(training)
    fit_ms=(time.perf_counter()-started)*1000
    # Untimed warm-up avoids charging first sparse transform initialization.
    predict(model,{"id":"warmup","language":"en","category":"warmup","stage":"final",
                   "conversation":[{"role":"user","content":"Good evening"}],"expected":{"decision":"TALK"}})
    rows=[predict(model,c) for c in cases]
    by_lang=defaultdict(list);by_cat=defaultdict(list)
    for r in rows:by_lang[r["language"]].append(r);by_cat[r["category"]].append(r)
    from sklearn import __version__ as sklearn_version
    lat=[r["latency_ms"] for r in rows]
    return {"model":"word/char TF-IDF + multiclass logistic regression + fixed abstention",
            "scope":"decision-only, no tool names/arguments emitted, no agent actions",
            "training_rows":len(training),"training_by_decision":dict(Counter(r["decision"] for r in training)),
            "heldout_rows":len(cases),"exact_normalized_train_test_overlap":len(overlap),
            "thresholds":{"TOOL":{"prob":TOOL_MIN_PROB,"margin":TOOL_MIN_MARGIN},
                          "NON_TOOL":{"prob":NON_TOOL_MIN_PROB,"margin":NON_TOOL_MIN_MARGIN}},
            "threshold_policy":"Fixed before evaluation, not tuned on heldout cases; probabilities not calibrated confidence guarantees.",
            "feature_count":sum(len(t.vocabulary_) for _,t in model.named_steps["features"].transformer_list),
            "sklearn_version":sklearn_version,"fit_ms":fit_ms,
            "metrics":metrics(rows),"by_language":{k:metrics(v) for k,v in sorted(by_lang.items())},
            "by_category":{k:metrics(v) for k,v in sorted(by_cat.items())},
            "latency":{"scope":"classifier-only measured on this host, not speech/model inference",
                       "samples":len(lat),"p50_ms":_percentile(lat,.5),"p95_ms":_percentile(lat,.95)},
            "per_case":rows,
            "limitations":["Synthetic data, same author created both sets independently; no cross-author robustness claim",
                           "Intent classifier ignores prior context except a partial-transcript guard; may abstain on corrections or ambiguous commands",
                           "No tool/argument generation and no actual side effects; low FPR alone can reflect high abstention",
                           "No statistical calibration or production permission to execute tools",
                           "Not a full language model and not proof of overall voice assistant quality"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training",type=Path,default=HERE/"reflex_training.jsonl")
    parser.add_argument("--cases",type=Path,default=HERE/"relay_live_cases.jsonl")
    parser.add_argument("--tools",type=Path,default=HERE/"relay_tools.json")
    parser.add_argument("--output",type=Path)
    a=parser.parse_args()
    training=load_jsonl(a.training);cases=load_jsonl(a.cases)
    spec=json.loads(a.tools.read_text(encoding="utf-8"));validate_cases(cases,spec)
    result=evaluate_reflex(training,cases)
    result["training_sha256"]=_hash(a.training);result["fixture_sha256"]=_hash(a.cases)
    payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if a.output:a.output.write_text(payload+"\n",encoding="utf-8")
    else:print(payload)
    print(json.dumps({"metrics":result["metrics"],"latency":result["latency"]},indent=2),flush=True)


if __name__=="__main__":main()
