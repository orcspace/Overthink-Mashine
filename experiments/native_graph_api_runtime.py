"""Validate a previously exported local graph derivative through its API.

Use only an explicit registry and source/candidate IDs from native_graph_api_export.
Writes aggregate candidate-only cache checks, not registry paths or IDs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from fastapi.testclient import TestClient
from overthink.api import create_app

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--source-id",required=True)
    p.add_argument("--candidate-id",required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if not 1<=a.threads<=16:raise ValueError("Invalid thread count")
    import torch
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    started=time.perf_counter()
    with TestClient(create_app(a.registry),base_url="http://localhost") as client:
        response=client.post("/api/validate",json={"base_id":a.source_id,"other_id":a.candidate_id,
                    "token_ids":[[1,4,8,13],[2,7,11]],"steps":3,"device":"cpu","dtype":"float32"})
        response.raise_for_status()
        x=response.json()
        if x["validation_kind"]!="graph_execution_cache_consistency" or x["parity_with_original"]!="not_expected":
            raise RuntimeError("Expected candidate-only graph validation")
        if x.get("actual_floating_parameter_dtypes")!=["float32"]:
            raise RuntimeError("Requested FP32 graph parameter dtype not verified")
        allowed=("model_type","model_class","layer_count","parameter_count","layer_types","layer_intermediate_sizes",
                 "ignored_inference_only_mtp_tensors","device","dtype","actual_floating_parameter_dtypes","attention_backend","graph_configuration",
                 "candidate_sha256","loaded","passed","check_count","checks","steps","atol","rtol","max_abs",
                 "validation_kind","parity_with_original","runtime_validation","limitation")
        report={k:x[k] for k in allowed if k in x}
        report["source"]="Qwen/Qwen3.5-0.8B official checkpoint derivative"
        report["threads"]=torch.get_num_threads()
        report["requested_dtype_verified"]=True
        report["validation_elapsed_seconds"]=time.perf_counter()-started
        a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k not in ("checks","layer_types","layer_intermediate_sizes")},indent=2),flush=True)
        if not report["passed"]:raise SystemExit("Candidate cache consistency did not pass")
if __name__=="__main__":main()
