"""Opt-in real checkpoint export+reload verification (local only).

Creates a new safetensors derivative and manifest outside the source/project.
Verifies actual end-to-end logits/cache with the native custom adapter. Neither
the derivative nor the source model is pushed/published.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from overthink.surgery import dry_run,apply_operations
from overthink import runtime


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--derivative",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--layers",default=",".join(str(i) for i in range(1,23)))
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    project=Path(__file__).resolve().parents[1]
    if project in a.derivative.resolve().parents:
        raise ValueError("Real model exports must be outside project")
    indices=[int(i) for i in a.layers.split(",")]
    if not indices or len(indices)!=len(set(indices)):
        raise ValueError("Unique layer indices required")
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(a.threads);torch.manual_seed(2026)
    ops=[{"op":"grouped_moe","prefix":f"model.language_model.layers.{i}.mlp",
           "groups":8,"copies":2} for i in indices]
    plan=dry_run(a.model,ops)
    print("PLAN",plan["original_parameters"],plan["parameters"],plan["bytes"],flush=True)
    export=apply_operations(a.model,ops,a.derivative)
    tok=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
    ids=[tok(s,add_special_tokens=False)["input_ids"]
           for s in ("Hi Lumi. What time is it?","Люми, открой калькулятор.")]
    print("EXPORTED",export["output_sha256"],flush=True)
    validation=runtime.validate_runtime(a.model,a.derivative,token_ids=ids,
                          device="cpu",dtype="float32",base_model_dir=a.model)
    report={"op_count":len(ops),"layers":indices,
            "serialized_parameters_before":export["original_parameters"],
            "serialized_parameters_after":export["parameters"],
            "parameter_delta":export["parameter_delta"],"serialized_bytes":export["bytes"],
            "output_sha256":export["output_sha256"],"metadata_verified":export["validation"],
            "runtime_validation":validation,
            "limitation":"Export verified but not a trained checkpoint, no native deployment."}
    a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)
    if not validation["passed"]:
        raise SystemExit("Actual exported model failed parity")


if __name__=="__main__":
    main()
