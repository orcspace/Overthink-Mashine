"""Recompute frozen blind SFT metrics and source digests without inference."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from benchmarks.evaluate_relay import evaluate,load_jsonl

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    report_path=Path("experiments/qwen35_output_adapter_sft_report.json")
    x=json.loads(report_path.read_text())
    b=x["independent_blind48"]
    fixture=Path("benchmarks/output_adapter_blind_v4.jsonl")
    protocol=Path("benchmarks/output_adapter_blind_v4_protocol.json")
    raw=Path("benchmarks/reports/qwen35_output_adapter_blind48_predictions.jsonl")
    train=Path("benchmarks/output_adapter_training.jsonl")
    rows=load_jsonl(raw);cases=load_jsonl(fixture)
    checks={
        "frozen_selection_recorded":x["frozen_before_original98_and_blind"] is True,
        "base_no_gradients":x["training"]["base_gradient_count"]==0,
        "base_parameter_versions_unchanged":x["training"]["frozen_backbone_parameter_versions_unchanged"] is True,
        "blind_complete":b["complete"] is True,
        "fixture_sha":sha(fixture)==b["fixture_sha256"],
        "blind_protocol_sha":sha(protocol)==b["protocol_sha256"],
        "train_sha":sha(train)==x["train_sha256"],
        "training_protocol_sha":sha("benchmarks/output_adapter_protocol.json")==x["protocol_sha256"],
        "frozen_adapter_same_hash":b["frozen_adapter_sha256"]==x["adapter_file"]["sha256"],
        "unique_paired_ids":len({r["id"] for r in rows})==48 and len(rows)==48 and {r["id"] for r in rows}=={r["id"] for r in cases},
        "no_weights_in_report":x["weights_included"] is False,
    }
    spec=json.loads(Path("benchmarks/relay_tools.json").read_text())
    reports={k:evaluate(cases,[row[k] for row in rows],spec) for k in ("dense","adapter")}
    for k,r in reports.items():checks[k+"_all_metrics_exact"]=r["metrics"]==b[k]["metrics"]
    a={r["id"]:r for r in reports["dense"]["per_case"]}
    c={r["id"]:r for r in reports["adapter"]["per_case"]}
    paired={"both_exact":sum(a[k]["exact"] and c[k]["exact"] for k in a),
            "dense_only_exact":sum(a[k]["exact"] and not c[k]["exact"] for k in a),
            "adapter_only_exact":sum(not a[k]["exact"] and c[k]["exact"] for k in a),
            "neither_exact":sum(not a[k]["exact"] and not c[k]["exact"] for k in a),"paired_cases":len(a)}
    checks["paired_exact_counts"]=paired==b["paired"]
    no=[k for k in a if not a[k]["expected_tool"]]
    fp={"both_proposed_tool":sum(a[k]["predicted_tool"] and c[k]["predicted_tool"] for k in no),
        "dense_only_proposed_tool":sum(a[k]["predicted_tool"] and not c[k]["predicted_tool"] for k in no),
        "adapter_only_proposed_tool":sum(not a[k]["predicted_tool"] and c[k]["predicted_tool"] for k in no),
        "neither_proposed_tool":sum(not a[k]["predicted_tool"] and not c[k]["predicted_tool"] for k in no),
        "paired_non_tool_cases":len(no)}
    checks["paired_false_proposal_counts"]=fp==b["paired_non_tool_proposals"]
    out={"scope":"Read-only recomputation on saved synthetic predictions and hashes. No model inference or retraining. Cannot prove independent sampling or production safety.",
         "checks":checks,"passed":sum(checks.values()),"total":len(checks),"all_pass":all(checks.values()),
         "report_sha256":sha(report_path),"predictions_sha256":sha(raw),"paired":paired,"paired_non_tool":fp}
    print(json.dumps(out,indent=2))
    return out

if __name__=="__main__":
    result=main();raise SystemExit(0 if result["all_pass"] else 1)
