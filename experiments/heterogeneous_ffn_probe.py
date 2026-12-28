"""Dev-only heterogeneous physical FFN budgets under matched nominal width.

No optimizer training or heldout-based width selection. One FP32 source model,
same 22 middle layers and calibration/dev/eval prompts as compact_native_probe.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path

import numpy as np

from overthink import runtime
from experiments import compact_native_probe as compact
from experiments.sequential_switchback_probe import capture_hidden_teacher
from experiments.compact_ffn_probe import metrics


def allocate_widths(layer_costs, target, choices):
    """Exact minimum additive dev error at fixed summed width via DP."""
    choices=tuple(int(x) for x in choices)
    if not choices or min(choices)<=0 or len(set(choices))!=len(choices):
        raise ValueError("Widths must be unique and positive")
    if not layer_costs:
        raise ValueError("No layers")
    n=len(layer_costs)
    if not n*min(choices)<=target<=n*max(choices):
        raise ValueError("Budget unavailable")
    states={0:(0.0,())}
    for j,costs in enumerate(layer_costs):
        if set(costs)!=set(choices) or any(not np.isfinite(c) or c<0 for c in costs.values()):
            raise ValueError("Invalid/nonfinite per-layer costs")
        out={}
        remain=n-j-1
        for previous,(val,path) in states.items():
            for w in choices:
                total=previous+w
                if not total+remain*min(choices)<=target<=total+remain*max(choices):
                    continue
                proposal=(val+float(costs[w]),path+(w,))
                if total not in out or proposal<out[total]:
                    out[total]=proposal
        states=out
    if target not in states:
        raise ValueError("No exact budget allocation")
    value,path=states[target]
    return {"widths":list(path),"sum_width":sum(path),"cost":value}


def restore_switchback(layer,selected):
    """Restore original physical layout from internally reordered exact Full."""
    sb=layer.mlp
    width=sb.native.gate_proj.weight.shape[0]
    permutation=np.concatenate([selected,np.setdiff1d(np.arange(width),selected)])
    inverse=np.argsort(permutation)
    down=sb.native.down_proj.weight.detach().float().cpu().numpy()
    original=np.ascontiguousarray(down[:,inverse])
    layer.mlp=compact.narrow_ffn(sb.native,inverse,original)


def run(model,tokenizer,widths=(1792,2240,2688,3136,3584),uniform_width=2688,repeats=3):
    native=runtime.text_layers(model)
    if len(native)!=24:
        raise RuntimeError("Expected 24-layer Qwen3.5")
    layers={i:native[i][1] for i in range(1,23)}
    if any(layer.mlp.gate_proj.weight.shape[0]!=3584 for layer in layers.values()):
        raise RuntimeError("Expected unmodified 3584 teacher")
    if uniform_width not in widths or max(widths)>3584:
        raise ValueError("Width choices must include uniform control and stay within full width")
    ids=[tokenizer(p,add_special_tokens=False)["input_ids"] for p in compact.FIXED_EVAL_PROMPTS]
    before=runtime.probe_logits(model,ids)
    base=compact.count_loaded(model)
    train=compact.capture_teacher(model,tokenizer,layers,compact.TRAIN_PROMPTS)
    dev=compact.capture_teacher(model,tokenizer,layers,compact.DEV_PROMPTS)
    # Hidden-relative reconstruction is a better local budget proxy than
    # treating a tiny-output MLP error the same as a large residual-stream error.
    # It is still not measured downstream sensitivity.
    dev_post=capture_hidden_teacher(model,tokenizer,layers,compact.DEV_PROMPTS)
    costs={}
    details={}
    for i,layer in layers.items():
        down=layer.mlp.down_proj.weight.detach().float().cpu().numpy()
        costs[i]={};details[i]={}
        for width in widths:
            selected,weights,refit,report=compact.calibrate_layer(down,train[i],dev[i],width)
            # Full layer is unchanged, even if a minuscule rounding-only refit
            # appears better on dev. Its actual error relative to itself is zero.
            mlp_cost=0.0 if width==3584 else min(v["development"]["mean"] for v in report["development_candidates"])
            av,yv=dev[i]
            denom=compact._denom(dev_post[i],1e-10)
            dev_cost=0.0 if width==3584 else metrics(yv,av[:,selected]@refit.T,denom)["mean"]
            costs[i][width]=dev_cost
            details[i][str(width)]={"dev_hidden_relative_mean":dev_cost,"dev_mlp_relative_mean":mlp_cost,
                "lambda":None if width==3584 else report["choice"]}
        print("DEV_COST",i,costs[i],flush=True)
    choice=allocate_widths(list(costs.values()),len(layers)*uniform_width,widths)
    selected_widths=dict(zip(layers,choice["widths"]))
    result={"source":"Local official Qwen/Qwen3.5-0.8B checkpoint", "baseline":base,
            "choices":list(widths),"uniform_width":uniform_width,
            "allocated_widths":selected_widths,"sum_width":choice["sum_width"],
            "uniform_cost":sum(x[uniform_width] for x in costs.values())/len(layers),
            "heterogeneous_cost":choice["cost"]/len(layers),
            "per_layer_development_costs":details,"train_rows":len(train[1][0]),
            "development_rows":len(dev[1][0]),"eval_prompts":compact.FIXED_EVAL_PROMPTS,
            "objective":"Sum development-only MLP output residual normalized by actual teacher post-layer hidden norm, among width-specific lambda candidates selected by MLP-relative development error; restricted-candidate additive local proxy, not jointly optimized lambda or logit sensitivity.",
            "limits":"Dev-only additive layer-local reconstruction proxy; cannot establish end-to-end quality. Model selection fixed prior to heldout probes. Uniform uses packed Switchback fast while heterogeneous is physically shrunk; timings are diagnostic, not an apples-to-apples implementation comparison."}
    # Evaluate uniform width with exact full restoration before heterogeneous path.
    uniform_masks={}
    for i,layer in layers.items():
        down=layer.mlp.down_proj.weight.detach().float().cpu().numpy()
        idx,_,refit,_=compact.calibrate_layer(down,train[i],dev[i],uniform_width)
        uniform_masks[i]=idx
        layer.mlp=compact.make_native_switchback(layer.mlp,idx,refit)
        layer.mlp.mode="fast"
    result["uniform_refit"]=compact.eval_fixed(model,ids,before,repeats)
    for i,layer in layers.items():
        restore_switchback(layer,uniform_masks[i])
    del uniform_masks;gc.collect()
    result["restore_original"]=runtime.compare_logits(before,runtime.probe_logits(model,ids))
    if not result["restore_original"]["passed"]:
        raise RuntimeError("Failed to restore original model before independent heterogeneous comparison")
    for i,layer in layers.items():
        if selected_widths[i]==3584:
            train.pop(i);dev.pop(i)
            continue # preserve sensitive full-width layer exactly
        down=layer.mlp.down_proj.weight.detach().float().cpu().numpy()
        idx,_,refit,_=compact.calibrate_layer(down,train.pop(i),dev.pop(i),selected_widths[i])
        compact.narrow_ffn(layer.mlp,idx,refit)
    del train,dev;gc.collect()
    result["heterogeneous_counts"]=compact.count_loaded(model)
    expected=base["text_unique"]-3*1024*(22*3584-choice["sum_width"])
    result["matched_budget_verified"]=result["heterogeneous_counts"]["text_unique"]==expected
    if not result["matched_budget_verified"]:
        raise RuntimeError("Physical parameter count mismatch")
    result["heterogeneous_refit"]=compact.eval_fixed(model,ids,before,repeats)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--revision",default=None)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    if a.report.exists():raise FileExistsError("Refusing overwrite")
    if not 1<=a.threads<=8 or not 1<=a.repeats<=20:raise ValueError("Invalid thread/repeat count")
    import torch
    from transformers import AutoTokenizer
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(a.threads)
    fingerprint=compact.source_fingerprint(a.model)
    with threadpool_limits(limits=a.threads,user_api="blas"):
        model,_=runtime.load_runtime(a.model,device="cpu",dtype="float32")
        tok=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
        r=run(model,tok,repeats=a.repeats)
        r.update({"revision":a.revision,"revision_basis":"Caller-supplied pin; local file digests identify loaded bytes",
                  "source_files":fingerprint,"dtype":"float32","device":"cpu","threads":a.threads})
        a.report.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        print("REPORT",a.report,flush=True)

if __name__=="__main__":
    main()
