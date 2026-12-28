"""Blind evaluation of an already-frozen output adapter, no training or reselection."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from overthink import runtime
from experiments import output_adapter_sft as sft


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--frozen-dir",type=Path,required=True)
    p.add_argument("--blind",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--deadline-utc")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--limit",type=int,default=108)
    a=p.parse_args(argv)
    if not 1<=a.limit<=256 or not 1<=a.threads<=16:
        p.error("Invalid bounded blind evaluation settings")
    deadline=(datetime.fromisoformat(a.deadline_utc.replace("Z","+00:00")) if a.deadline_utc else None)
    if deadline and deadline.tzinfo is None:
        p.error("Deadline requires timezone")
    sft.check_deadline(deadline)

    frozen=json.loads((a.frozen_dir/"report.json").read_text())
    if not frozen.get("frozen_before_original98_and_blind") or "adapter_file" not in frozen:
        raise ValueError("Adapter selection was not frozen")
    path=a.frozen_dir/"output_adapter.safetensors"
    if sft.sha_file(path)!=frozen["adapter_file"]["sha256"]:
        raise ValueError("Frozen adapter digest mismatch")
    weights=list(a.model.glob("*.safetensors"))
    if len(weights)!=1 or sft.sha_file(weights[0])!=frozen["weight_sha256"]:
        raise ValueError("Source model digest mismatch")
    shape=frozen["adapter_shape"]
    if len(shape)!=3 or shape[0]!=shape[2] or shape[1]!=64:
        raise ValueError("Frozen adapter shape mismatch")
    gate=float(frozen["training"]["chosen"]["gate"])
    if not 0<=gate<=1:
        raise ValueError("Invalid frozen gate")
    bench=sft.ROOT/"benchmarks"
    spec=json.loads((bench/"relay_tools.json").read_text())
    if hashlib.sha256(sft.system_prompt(spec).encode()).hexdigest()!=frozen["prompt_sha256"]:
        raise ValueError("Pinned prompt differs from frozen selection")
    if sft.sha_file(bench/"run_relay_baseline.py")!=frozen.get("runner_script_sha256"):
        raise ValueError("Greedy benchmark runner changed since adapter selection")
    train=sft.load_jsonl(bench/"output_adapter_training.jsonl")
    dev=sft.choose_dev(sft.load_jsonl(bench/"schema_gate_dev.jsonl"),sft.load_jsonl(bench/"reflex_dev.jsonl"))
    if [r["id"] for r in dev]!=frozen["dev_ids"] or sft.sha_file(bench/"output_adapter_training.jsonl")!=frozen["train_sha256"]:
        raise ValueError("Frozen training/development provenance differs")

    # The independent blind file is opened only after frozen hashes/gate verified.
    blind=sft.load_jsonl(a.blind)
    sft.validate_cases(blind,spec)
    sft.check_disjoint(train,blind);sft.check_disjoint(dev,blind)
    rows=sft.stratified_limit(blind,a.limit)
    if sft.ROOT in a.output_dir.resolve().parents:
        raise ValueError("Keep raw blind experiment outputs outside public project")
    a.output_dir.mkdir(exist_ok=False,parents=True)
    result={"source_model":frozen["source_model"],"source_revision":frozen["source_revision"],
            "weight_sha256":frozen["weight_sha256"],"prompt_sha256":frozen["prompt_sha256"],
            "frozen_adapter_sha256":frozen["adapter_file"]["sha256"],"chosen":frozen["training"]["chosen"],
            "blind_source_sha256":sft.sha_file(a.blind),"blind_total_cases":len(blind),
            "blind_case_ids":[r["id"] for r in rows],"train_dev_input_overlap":0,
            "protocol":"Frozen development choice checked before opening independent blind fixture; no training, gate reselection or tool execution."}
    out=a.output_dir/"report.json"
    def save():out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    save()
    import torch
    from transformers import AutoTokenizer
    from safetensors.torch import load_file
    torch.set_num_threads(a.threads);torch.manual_seed(sft.SEED)
    model,_=runtime.load_runtime(a.model,device="cpu",dtype="float32")
    tokenizer=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
    adapter=sft.make_output_adapter(shape[0],shape[1]).eval()
    adapter.load_state_dict(load_file(str(path),device="cpu"),strict=True)
    for p in adapter.parameters():p.requires_grad_(False)
    result["dense"]=sft.benchmark(model,tokenizer,adapter,0,rows,spec,a.output_dir/"dense.jsonl",deadline)
    save()
    result["adapter"]=sft.benchmark(model,tokenizer,adapter,gate,rows,spec,a.output_dir/"adapter.jsonl",deadline)
    result["complete"]=result["dense"]["completed"] and result["adapter"]["completed"]
    save()
    print(json.dumps({"dense":result["dense"]["metrics"],"adapter":result["adapter"]["metrics"],
                      "chosen":result["chosen"],"complete":result["complete"]},indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
