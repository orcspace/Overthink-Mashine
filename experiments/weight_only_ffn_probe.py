"""Fixed INT8 weight reconstruction in unchanged float32 native FFN linears.

Uses the exact per-channel qint8 weights from the dynamic INT8 challenger,
then dequantizes each once into its original native float32 Linear. Activations
remain floating point. This isolates weight quantization's numerical effect
from dynamically chosen activation ranges. No packed inference, memory or
speed claim; no weight export.
"""
from __future__ import annotations
import argparse
import json
import gc
import math
from pathlib import Path
from overthink import runtime
from experiments.native_int8_ffn_probe import (
    PROMPTS, quantize_linear, _checkpoint_digests, _forward, _one, discrepancy,
    summarize_checks, _named_storage, cache_diagnostic_gate,
)

def reconstruct_linear(linear):
    import torch
    q,accounting=quantize_linear(linear)
    # Reuse PyTorch's actual dynamic weight quantizer, not a separate
    # reference rule, to isolate only the activation-quantization effect.
    reconstructed=q.weight().dequantize()
    if reconstructed.dtype!=torch.float32 or tuple(reconstructed.shape)!=tuple(linear.weight.shape):
        raise RuntimeError("Unexpected qint8 reconstruction")
    with torch.no_grad():
        delta=(reconstructed-linear.weight).double()
        error_sq=float(delta.square().sum())
        signal_sq=float(linear.weight.double().square().sum())
        linear.weight.copy_(reconstructed)
    return {**accounting,"error_sq":error_sq,"signal_sq":signal_sq,
            "relative_weight_l2":math.sqrt(error_sq/max(signal_sq,1e-30))}

def reconstruct_model(model):
    layers=runtime.text_layers(model)
    before={n:(id(p),p.data_ptr(),tuple(p.shape),str(p.dtype)) for n,p in model.named_parameters()}
    modules={n:id(m) for n,m in model.named_modules()}
    stats=[]
    for i,(_,layer) in sorted(layers.items()):
        for name in ("gate_proj","up_proj","down_proj"):
            s=reconstruct_linear(getattr(layer.mlp,name))
            stats.append({"layer":i,"projection":name,**s})
    after={n:(id(p),p.data_ptr(),tuple(p.shape),str(p.dtype)) for n,p in model.named_parameters()}
    if before!=after or modules!={n:id(m) for n,m in model.named_modules()}:
        raise RuntimeError("Weight-only reconstruction must preserve native module and parameter identity")
    return {"reconstructed_projections":len(stats),"reconstructed_weights":sum(r["weights"] for r in stats),
            "all_module_and_parameter_identities_preserved":True,
            "stored_native_dtype":"float32",
            "relative_weight_l2":math.sqrt(sum(r["error_sq"] for r in stats)/max(sum(r["signal_sq"] for r in stats),1e-30)),
            "projection_stats":stats}

def capture(model,ids,continuations=None):
    import torch
    if continuations is None:
        continuations=[]
        with torch.inference_mode():
            for tokens in ids:
                with runtime.fresh_text_state(model):
                    continuations.append(_forward(model,tokens,use_cache=False).logits.argmax(-1).reshape(1,1))
    outputs=[]; checks=[]
    for i,(tokens,next_token) in enumerate(zip(ids,continuations)):
        a,b,f,_,_=_one(model,tokens,next_token,fresh_check=True)
        outputs.append((a,b))
        checks.append({"prompt":i,**discrepancy(f,b)})
    return outputs,continuations,{"cache_vs_fresh":summarize_checks(checks),"cache_checks":checks}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True);p.add_argument("--revision")
    p.add_argument("--report",required=True,type=Path);p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if not 1<=a.threads<=16:raise ValueError("Invalid thread count")
    import torch
    from transformers import AutoTokenizer
    if "x86" not in torch.backends.quantized.supported_engines:raise RuntimeError("x86 qint8 weight quantizer unavailable")
    torch.backends.quantized.engine="x86";torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(2026)
    fingerprint=_checkpoint_digests(a.model)
    model,_=runtime.load_runtime(a.model,device="cpu",dtype="float32")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    ids=[tok(s,add_special_tokens=False,return_tensors="pt").input_ids for s in PROMPTS]
    storage_before=_named_storage(model)
    base,cont,baseline=capture(model,ids)
    print("BASELINE CACHE",json.dumps(baseline["cache_vs_fresh"]),flush=True)
    weights=reconstruct_model(model);gc.collect()
    if _named_storage(model)!=storage_before:raise RuntimeError("Unexpected changed native storage")
    cand,_,candidate=capture(model,ids,cont)
    checks=[{"prompt":i,"stage":stage,**discrepancy(x,y)} for i,(src,dst) in enumerate(zip(base,cand))
            for stage,x,y in zip(("prefill","cached_decode"),src,dst)]
    report={"scope":"Actual native Qwen FP32 inference with fixed per-channel qint8 reconstructed weights, no quantized activation/kernel.",
            "source":"Qwen/Qwen3.5-0.8B official local checkpoint","source_revision":a.revision,"source_files":fingerprint,
            "device":"cpu","threads":torch.get_num_threads(),"torch":torch.__version__,"prompt_count":len(ids),
            "token_lengths":[i.shape[1] for i in ids],"same_prompt_protocol_as_native_dynamic_int8":True,
            "weight_reconstruction":weights,"baseline":baseline,"candidate":candidate,
            "numerical_comparison":summarize_checks(checks),"checks":checks,
            "cache_consistency_gate":{"baseline":cache_diagnostic_gate(baseline["cache_vs_fresh"]),
                                      "candidate":cache_diagnostic_gate(candidate["cache_vs_fresh"])},
            "native_parameter_storage_unchanged":True,
            "limitations":["No packed weight runtime; all reconstructed weights remain float32 in actual native linears.",
                           "No measured or claimed speed/RAM gain. Diagnostic isolates fixed weights from dynamic activation quantization.",
                           "Two fixed last-token logit stages per synthetic prompt; no task accuracy or deployment claim."]}
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("WEIGHTS",weights["relative_weight_l2"],flush=True)
    print("CACHE",json.dumps(candidate["cache_vs_fresh"]),flush=True)
    print("LOGITS",json.dumps(report["numerical_comparison"]),flush=True)

if __name__=="__main__":main()
