"""Paired, descriptive analysis of the frozen decision head vs dense generation.

Uses the same benchmark cases, never tunes the model or thresholds. Decision-only
comparison does not give the classifier credit for tool names or arguments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def wilson(successes: int, trials: int, z: float = 1.959963984540054) -> dict:
    if not 0 <= successes <= trials:
        raise ValueError("invalid counts")
    if not trials:
        return {"count": successes, "total": trials, "rate_pct": None, "wilson95_pct": None}
    p = successes / trials
    denom = 1 + z*z/trials
    centre = (p + z*z/(2*trials))/denom
    half = z * math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials))/denom
    return {"count": successes, "total": trials, "rate_pct": 100*p,
            "wilson95_pct": [max(0., 100*(centre-half)), min(100., 100*(centre+half))]}


def paired(before: list[bool], after: list[bool]) -> dict:
    if len(before) != len(after):
        raise ValueError("unmatched cases")
    wins = sum(not a and b for a,b in zip(before,after))
    losses = sum(a and not b for a,b in zip(before,after))
    same_correct = sum(a and b for a,b in zip(before,after))
    n = wins + losses
    # Exact two-sided binomial McNemar, no approximate chi-square.
    p = min(1., 2 * sum(math.comb(n,k) for k in range(min(wins,losses)+1))/(2**n))
    return {"baseline": wilson(sum(before),len(before)), "reflex":wilson(sum(after),len(after)),
            "both_correct":same_correct, "both_wrong":len(before)-same_correct-wins-losses,
            "reflex_only_correct":wins,"baseline_only_correct":losses,
            "delta_percentage_points":100*(wins-losses)/len(before) if before else None,
            "paired_exact_mcnemar_p":p}


def compare(dense: dict, reflex: dict) -> dict:
    a = dense.get("per_case", [])
    b = reflex.get("selected_decision_rows", [])
    ids_a = {r["id"]:r for r in a}; ids_b = {r["id"]:r for r in b}
    if len(a)!=len(ids_a) or len(b)!=len(ids_b) or not a or set(ids_a)!=set(ids_b):
        raise ValueError("duplicate or unmatched report IDs")
    if not dense.get("complete") or any(not r["present"] for r in a):
        raise ValueError("dense report incomplete; no matched-case inference")
    if dense["metadata"]["fixture_sha256"] != reflex["source_sha256"]["heldout"]:
        raise ValueError("fixture hash mismatch")
    for k,r in ids_a.items():
        other=ids_b[k]
        if (r["expected"]["decision"],r["language"],r["category"],r["stage"]) != (other["expected"],other["language"],other["category"],other["stage"]):
            raise ValueError("gold or grouping mismatch")
    def group(keys):
        dense_correct=[bool(ids_a[k]["decision_correct"]) for k in keys]
        reflex_correct=[ids_b[k]["expected"]==ids_b[k]["decision"] for k in keys]
        no_tool=[k for k in keys if not ids_a[k]["expected_tool"]]
        gold_tool=[k for k in keys if ids_a[k]["expected_tool"]]
        # Success here means no TOOL proposal; not execution safety.
        dense_avoid=[not ids_a[k]["predicted_tool"] for k in no_tool]
        reflex_avoid=[ids_b[k]["decision"]!="TOOL" for k in no_tool]
        return {"decision_accuracy":paired(dense_correct,reflex_correct),
                "avoid_false_tool_proposal":paired(dense_avoid,reflex_avoid),
                "tool_decision_recall":{"baseline":wilson(sum(ids_a[k]["predicted_tool"] for k in gold_tool),len(gold_tool)),
                                       "reflex":wilson(sum(ids_b[k]["decision"]=="TOOL" for k in gold_tool),len(gold_tool))}}
    keys=list(ids_a)
    return {"scope":"Paired descriptive metrics on the same synthetic bilingual fixture. Frozen head trained/dev-calibrated separately; dense zero-shot generation uses a different protocol. Not matched training, not a representative population, not action or end-to-end safety/speed proof.",
            "fixture_sha256":dense["metadata"]["fixture_sha256"],"all_cases":group(keys),
            "by_language":{lang:group([k for k in keys if ids_a[k]["language"]==lang]) for lang in sorted({r["language"] for r in a})},
            "limitations":["Intervals express binomial sample uncertainty under an illustrative independent-trial assumption; synthetic templates may correlate.",
                           "McNemar is descriptive on this fixture, not broad statistical generalization. No adjustment for exploratory subgroup tests.",
                           "No action/argument credit is assigned to a decision-only head. An abstention may avoid a false proposal while not selecting the correct decision."]}


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("--dense",type=Path,default=Path("experiments/qwen35_full98_baseline_report.json"))
    p.add_argument("--reflex",type=Path,default=Path("benchmarks/reports/frozen_qwen_reflex_joint.json"))
    p.add_argument("--output",type=Path,default=Path("benchmarks/reports/paired_reflex_analysis.json"))
    args=p.parse_args()
    d=args.dense.read_bytes(); r=args.reflex.read_bytes()
    report=compare(json.loads(d),json.loads(r))
    report["source_sha256"]={"dense":hashlib.sha256(d).hexdigest(),"reflex":hashlib.sha256(r).hexdigest()}
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report["all_cases"],indent=2))

if __name__=="__main__":
    main()
