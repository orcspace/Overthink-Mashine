"""Opt-in matched real-Qwen routing evaluation using fixture and strict JSON.

No tools execute, no user/private text, no training. Each variant receives
exactly the same greedy tool-routing task, bounded generation and case IDs.
Outputs are incremental JSONL plus evaluation metrics.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from overthink import runtime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from run_relay_baseline import run_cases,system_prompt
from evaluate_relay import load_jsonl,evaluate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--threads",default=4,type=int)
    p.add_argument("--max-new-tokens",type=int,default=48)
    p.add_argument("--cases-per-cell",type=int,default=1)
    p.add_argument("--start-per-cell",type=int,default=1,help="Skip prompt-development candidates per category/language")
    p.add_argument("--variant",choices=["all","dense","all8","drop6","drop4"],default="all")
    a=p.parse_args()
    if not 1<=a.threads<=16 or not 1<=a.max_new_tokens<=128 or not 1<=a.cases_per_cell<=8 or a.start_per_cell<0:
        p.error("Invalid thread/token/case limit")
    if a.output_dir.exists():
        raise FileExistsError("Use fresh output directory")
    a.output_dir.mkdir(parents=True)
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(a.threads);torch.manual_seed(2026)
    spec=json.loads((ROOT/"benchmarks"/"relay_tools.json").read_text(encoding="utf-8"))
    all_cases=load_jsonl(ROOT/"benchmarks"/"relay_live_cases.jsonl")
    counters={}
    cases=[]
    for row in all_cases:
        cell=(row["language"],row["category"])
        n=counters.get(cell,0)
        if a.start_per_cell<=n<a.start_per_cell+a.cases_per_cell:
            cases.append(row)
        counters[cell]=n+1
    import hashlib
    metadata={"prompt_sha256":hashlib.sha256(system_prompt(spec).encode()).hexdigest(),
        "case_ids":[r["id"] for r in cases],"case_count":len(cases),
        "selection":f"skip {a.start_per_cell}, then {a.cases_per_cell} per language/category cell; heldout after prompt pilot",
        "max_new_tokens":a.max_new_tokens,"decode":"greedy",
        "device":"CPU","dtype":"float32","threads":a.threads,
        "benchmark":"closed synthetic routing only; no actual tool execution",
        "latency":"per-case measured tokenization, prefill and bounded generation, excludes ASR/TTS/model load",
        "variants":{}}
    report_path=a.output_dir/"report.json"
    def save():
        report_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    save()
    model,_=runtime.load_runtime(a.model,device="cpu",dtype="float32")
    tok=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
    def evaluate_variant(label):
        def progress(result):
            print(label,result["id"],result.get("decision"),round(result["latency_ms"],1),flush=True)
        with (a.output_dir/f"{label}.jsonl").open("x",encoding="utf-8") as output:
            rows=run_cases(model,tok,cases,spec,max_new_tokens=a.max_new_tokens,
                           device="cpu",warm_up=False,report=output,callback=progress)
        score=evaluate(cases,rows,spec)
        score["parse_failures"]=sum(bool(r.get("parse_error")) for r in rows)
        score["end_to_end_latency_measured"]=False
        metadata["variants"][label]=score
        save()
        print("SCORE",label,json.dumps(score["metrics"]),flush=True)
    if a.variant in ("all","dense"):
        evaluate_variant("dense")
    if a.variant!="dense":
        final=list(range(1,23))
        runtime.convert_runtime_model(model,final,groups=8,copies=2)
        modules=runtime.text_layers(model)
        for label,k in [("all8",8),("drop6",6),("drop4",4)]:
            if a.variant not in ("all",label):
                continue
            for i in final:
                modules[i][1].mlp.active_groups=k
            evaluate_variant(label)


if __name__=="__main__":
    main()
