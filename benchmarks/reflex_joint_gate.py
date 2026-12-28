"""Evaluate fixed lexical decision and frozen typed binder as an inert proposal gate."""
from __future__ import annotations
import hashlib,json,time
from pathlib import Path
from evaluate_relay import load_jsonl,_percentile
from reflex_benchmark import fit,TOOL_MIN_PROB,TOOL_MIN_MARGIN
from reflex_calibration import apply_policy,timed_lexical
from reflex_argument_binder import bind,SUPPORTED

HERE=Path(__file__).resolve().parent

def joint(cases, decisions, spec):
    by_id={r["id"]:r for r in decisions}
    if len(by_id)!=len(decisions) or set(by_id)!={c["id"] for c in cases}:
        raise ValueError("Decision case IDs do not match fixture exactly")
    out=[]
    for c in cases:
        d=by_id[c["id"]]
        start=time.perf_counter_ns()
        candidates=[b for t in SUPPORTED if (b:=bind(c,d["decision"],t,spec))["bound"]]
        binder_us=(time.perf_counter_ns()-start)/1e3
        e=c["expected"]
        exact=len(candidates)==1 and e["decision"]=="TOOL" and all(candidates[0].get(k)==e.get(k) for k in ("tool","arguments"))
        out.append({"id":c["id"],"expected":e,"classifier_decision":d["decision"],"candidates":candidates if len(candidates)==1 else [],
                    "exact":exact,"binder_us":binder_us,"classifier_ms":d.get("latency_ms")})
    gold=sum(r["expected"]["decision"]=="TOOL" for r in out)
    emitted=sum(bool(r["candidates"]) for r in out); exact=sum(r["exact"] for r in out)
    return {"cases":len(out),"gold_tool_cases":gold,"classifier_tool_decisions":sum(r["classifier_decision"]=="TOOL" for r in out),
        "proposals":emitted,"exact_proposals":exact,"wrong_proposals":emitted-exact,
        "gold_tool_coverage_pct":100*exact/gold if gold else None,
        "all_case_exact_proposal_pct":100*exact/len(out),"exact_precision_pct":100*exact/emitted if emitted else None,
        "fallback_cases":len(out)-emitted,"rows":out}

def main():
    train=load_jsonl(HERE/"reflex_training.jsonl"); cases=load_jsonl(HERE/"relay_live_cases.jsonl")
    spec=json.loads((HERE/"relay_tools.json").read_text())
    saved=json.loads((HERE/"reports/reflex_calibration.json").read_text())["lexical"]["calibration"]
    scores=timed_lexical(fit(train),cases)
    report={"scope":"Inert TOOL decision AND exactly one schema-valid typed grammar candidate; no actual tool execution; fixed rules and thresholds; non-TOOL paths unassessed.",
            "fixture_sha256":hashlib.sha256((HERE/"relay_live_cases.jsonl").read_bytes()).hexdigest(),
            "binder_sha256":hashlib.sha256((HERE/"reflex_argument_binder.py").read_bytes()).hexdigest(),
            "variants":{}}
    for name,p,m in [("fixed",TOOL_MIN_PROB,TOOL_MIN_MARGIN),("dev_calibrated",saved["tool_prob"],saved["tool_margin"])]:
        result=joint(cases,[apply_policy(r,p,m) for r in scores],spec)
        result["threshold"]={"p":p,"margin":m}
        report["variants"][name]=result
    (HERE/"reports/reflex_joint_gate.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:{a:b for a,b in v.items() if a!="rows"} for k,v in report["variants"].items()},indent=2))
if __name__=="__main__":main()
