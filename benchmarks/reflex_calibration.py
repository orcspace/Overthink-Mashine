"""Independent calibration for a decision-only Reflex lane.

Fit on training only, choose a conservative TOOL gate only on separate dev
examples, then evaluate held-out once. Risk authorization is a separate
application policy; classifier confidence never authorizes execution.
"""
from __future__ import annotations
import argparse
import json
import hashlib
import time
from collections import defaultdict
from pathlib import Path

from evaluate_relay import load_jsonl,validate_cases,_percentile
from reflex_benchmark import normalized,fit,metrics,NON_TOOL_MIN_PROB,NON_TOOL_MIN_MARGIN,DECISIONS

HERE=Path(__file__).resolve().parent
TOOL_PROBS=(.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,1.0)
TOOL_MARGINS=(.05,.10,.15,.20,.25,.30,.35,.40,.50,.60,.80,1.0)


def risk_policy(decision:str,stage:str,risk_tier:str|None=None,arguments_valid=False,
                has_owner_confirmation=False)->str:
    """Illustrative, inert policy result; DOES NOT execute anything.

    The trusted application must classify risk and validate typed arguments.
    A model supplies neither authoritative risk tier nor approval.
    """
    if stage!="final":
        # Even a partial cancellation transcript may only pause provisional
        # work; final accepted Stop is required for committed cancellation.
        return "WAIT_FOR_FINAL"
    if decision=="STOP":
        return "REQUEST_QUEUE_STOP"
    if decision!="TOOL":
        return "NO_EXECUTION"
    if not arguments_valid:
        return "DEFER_TO_ARGUMENT_AND_SCHEMA_VALIDATOR"
    if risk_tier in {"unknown",None}:
        return "REQUIRE_TRUSTED_RISK_CLASSIFICATION"
    if risk_tier in {"forbidden","unsupported"}:
        return "NO_EXECUTION"
    if risk_tier in {"external_side_effect","financial","destructive"}:
        return "REQUIRE_OWNER_CONFIRMATION" if not has_owner_confirmation else "HAND_TO_AUTHORIZED_TOOL_BROKER"
    if risk_tier in {"read_only","local_reversible"}:
        return "HAND_TO_AUTHORIZED_TOOL_BROKER"
    return "REQUIRE_OWNER_CONFIRMATION"


def validate_split(train,dev,test):
    if not train or not dev or not test:
        raise ValueError("Empty training/development/heldout split")
    for row in train:
        if (not isinstance(row.get("id"),str) or not row["id"] or
                not isinstance(row.get("text"),str) or not normalized(row["text"]) or
                row.get("decision") not in DECISIONS or row.get("language") not in {"en","ru"}):
            raise ValueError("Invalid training row")
    ids=[row["id"] for split in (train,dev,test) for row in split]
    if len(set(ids))!=len(ids):raise ValueError("Duplicate case ID across or within splits")
    a={normalized(r["text"]) for r in train}
    b={normalized(r["conversation"][-1]["content"]) for r in dev}
    c={normalized(r["conversation"][-1]["content"]) for r in test}
    if len(a)!=len(train) or len(b)!=len(dev) or len(c)!=len(test):
        raise ValueError("Duplicate normalized utterance in split")
    intersections={"train_dev":len(a&b),"train_test":len(a&c),"dev_test":len(b&c)}
    if any(intersections.values()):raise ValueError(f"Split overlap: {intersections}")
    return intersections


def top_record(case,classes,probabilities,latency_ms=None):
    # Every decision row has identical shape across lexical and Qwen heads.
    ranked=sorted(zip(map(float,probabilities),map(str,classes)),reverse=True)
    return dict(id=case["id"],language=case["language"],category=case["category"],
                stage=case["stage"],expected=case["expected"]["decision"],
                candidate=ranked[0][1],top_probability=ranked[0][0],
                margin=ranked[0][0]-ranked[1][0],latency_ms=latency_ms)


def apply_policy(score,tool_probability,tool_margin):
    r=dict(score)
    candidate=score["candidate"]
    if score["stage"]!="final":
        r.update(decision="NO_TOOL",abstained=False,reason="partial_guard")
    else:
        threshold,margin=(tool_probability,tool_margin) if candidate=="TOOL" else (NON_TOOL_MIN_PROB,NON_TOOL_MIN_MARGIN)
        abstain=score["top_probability"]<threshold or score["margin"]<margin
        r.update(decision="CLARIFY" if abstain else candidate,abstained=abstain,
                 reason="confidence_abstain" if abstain else "linear")
    # This classifier never identifies tools/arguments. All TOOL predictions
    # are deferred even when confidence is high.
    r["policy_stage"]=risk_policy(r["decision"],score["stage"])
    return r


def choose_tool_threshold(dev_scores):
    """Choose thresholds using only dev; prefer zero FPs, maximize recall."""
    candidates=[]
    for probability in TOOL_PROBS:
        for margin in TOOL_MARGINS:
            predictions=[apply_policy(s,probability,margin) for s in dev_scores]
            result=metrics(predictions)
            # Primary objective: no false-positive TOOL calls, then maximize
            # correct TOOL detections, then choose stricter threshold/margin.
            key=(-result["non_tool_false_positives"],result["correct_tool_decisions"],probability,margin)
            candidates.append((key,probability,margin,result))
    _,prob,margin,dev_metrics=max(candidates,key=lambda x:x[0])
    return {"tool_prob":prob,"tool_margin":margin,"development_metrics":dev_metrics,
            "search_grid":len(candidates),
            "selection_rule":"Minimize dev non-tool false positives; maximize correct TOOL decisions; tie = stricter thresholds.",
            "non_tool_prob":NON_TOOL_MIN_PROB,"non_tool_margin":NON_TOOL_MIN_MARGIN}


def matched_fixture_ids(cases):
    """Second case per category/language, matching generation experiment.

    Reporting subset only; cannot participate in development threshold selection.
    """
    buckets=defaultdict(list)
    for case in cases:buckets[(case["category"],case["language"])].append(case["id"])
    return {ids[1] for ids in buckets.values() if len(ids)>=2}


def summarize(rows):
    lang=defaultdict(list);cat=defaultdict(list)
    for r in rows:lang[r["language"]].append(r);cat[r["category"]].append(r)
    return {"metrics":metrics(rows),
            "by_language":{k:metrics(v) for k,v in sorted(lang.items())},
            "by_category":{k:metrics(v) for k,v in sorted(cat.items())}}


def timed_lexical(model,cases):
    records=[]
    classes=model.named_steps["classifier"].classes_
    # Warm-up is not a heldout example and no timing/decision is scored.
    model.predict_proba([normalized("hello")])
    for case in cases:
        t=time.perf_counter_ns()
        probabilities=model.predict_proba([normalized(case["conversation"][-1]["content"])])[0]
        elapsed=(time.perf_counter_ns()-t)/1e6
        records.append(top_record(case,classes,probabilities,elapsed))
    return records


def policy_report(dev_scores,test_scores):
    threshold=choose_tool_threshold(dev_scores)
    dev=[apply_policy(r,threshold["tool_prob"],threshold["tool_margin"]) for r in dev_scores]
    test=[apply_policy(r,threshold["tool_prob"],threshold["tool_margin"]) for r in test_scores]
    durations=[r["latency_ms"] for r in test if r["latency_ms"] is not None]
    aggregate={"calibration":threshold,"dev":summarize(dev),"heldout":summarize(test)}
    if durations:
        aggregate["heldout_decision_latency_ms"]={"samples":len(durations),"p50":_percentile(durations,.5),"p95":_percentile(durations,.95)}
    return aggregate, test


def lexical_experiment(train,dev,test):
    t=time.perf_counter();model=fit(train);fit_ms=1000*(time.perf_counter()-t)
    ds=timed_lexical(model,dev)
    # Freeze thresholds on development BEFORE computing test probabilities.
    threshold=choose_tool_threshold(ds)
    ts=timed_lexical(model,test)
    report,rows=policy_report(ds,ts)
    matched=matched_fixture_ids(test)
    report["matched_generation_subset_ids"]=sorted(matched)
    report["matched_generation_subset_decision_only"]=summarize([r for r in rows if r["id"] in matched])
    assert report["calibration"]==threshold
    return {"model":"word/char TF-IDF + logistic regression",
            "scope":"decision-only, classifier input is latest user utterance; no argument extraction",
            "fit_ms":fit_ms,**report}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training",type=Path,default=HERE/"reflex_training.jsonl")
    p.add_argument("--dev",type=Path,default=HERE/"reflex_dev.jsonl")
    p.add_argument("--cases",type=Path,default=HERE/"relay_live_cases.jsonl")
    p.add_argument("--tools",type=Path,default=HERE/"relay_tools.json")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    training=load_jsonl(args.training);dev=load_jsonl(args.dev);test=load_jsonl(args.cases)
    spec=json.loads(args.tools.read_text(encoding="utf-8"))
    validate_cases(dev,spec);validate_cases(test,spec)
    overlap=validate_split(training,dev,test)
    result={"training_rows":len(training),"development_rows":len(dev),"heldout_rows":len(test),
            "normalized_exact_text_overlap":overlap,
            "source_sha256":{"training":digest(args.training),"dev":digest(args.dev),"heldout":digest(args.cases)},
            "lexical":lexical_experiment(training,dev,test),
            "risk_policy":"Decision head never acts; final commit, typed argument validation, trusted risk classification and permission broker are independent. Unknown effects require trusted classification; external/financial/destructive actions additionally need specific owner approval; forbidden/unsupported actions cannot execute.",
            "limitations":["Small synthetic splits, independently authored but not statistically independent population samples.",
                           "Threshold calibration on dev is not production confidence calibration, and heldout measured once.",
                           "No tool/args generated or executed; latency is classifier-only, not audio/LLM latency."]}
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:args.output.write_text(text+"\n",encoding="utf-8")
    else:print(text)
    print(json.dumps(result["lexical"]["heldout"]["metrics"],indent=2))


if __name__=="__main__":main()
