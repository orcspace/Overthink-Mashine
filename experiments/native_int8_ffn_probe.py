"""Native CPU dynamic INT8 FFN projection experiment on a local Qwen checkpoint.

Only native gate/up/down Linear modules change; no model export, no GPU claims.
Quantized weights are per-output-channel qint8; activations are dynamically
quantized by the installed PyTorch CPU backend. Not the NumPy reference codec.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path
import time
import numpy as np
from overthink import runtime

# Fixed synthetic diagnostic prompts, not task labels or tuning data.
PROMPTS = (
    "Could you explain the difference between sleep and shutdown?",
    "Open nothing; tell me what a spreadsheet is.",
    "Please set the volume to sixty percent.",
    "Stop this operation; wait for the next command.",
    "Чем отличается файл от папки?",
    "Не запускай программу, просто объясни зачем она нужна.",
    "Поставь таймер на три минуты.",
    "Я передумал: покажи погоду, а приложения не открывай.",
)

def _named_storage(model):
    """Unique actual Parameter storage bytes, not packed module memory or RSS."""
    seen=set(); count=0; size=0
    for p in model.parameters():
        count+=p.numel(); storage=p.untyped_storage()
        key=(storage.data_ptr(),storage.nbytes())
        if key not in seen:size+=storage.nbytes();seen.add(key)
    return {"named_parameter_numel":int(count),"unique_parameter_storage_bytes":int(size)}

def quantize_linear(linear):
    import torch
    from torch.ao.quantization import per_channel_dynamic_qconfig
    if type(linear) is not torch.nn.Linear or linear.weight.device.type!="cpu" or linear.weight.dtype!=torch.float32:
        raise ValueError("Expected native CPU float32 Linear")
    if linear.bias is not None:
        raise ValueError("This experiment expects bias-free SwiGLU projections")
    linear.qconfig=per_channel_dynamic_qconfig
    q=torch.ao.nn.quantized.dynamic.Linear.from_float(linear)
    # Actual unpacked representation is inspectable; backend packed memory
    # includes backend-specific structures that Python cannot accurately size.
    w=q.weight()
    if w.dtype!=torch.qint8 or w.qscheme()!=torch.per_channel_affine or w.q_per_channel_axis()!=0:
        raise RuntimeError("Backend did not provide intended per-output-channel qint8")
    if tuple(w.shape)!=tuple(linear.weight.shape):
        raise RuntimeError("Changed Linear shape")
    if bool((w.q_per_channel_zero_points()!=0).any()):
        raise RuntimeError("Expected symmetric zero points")
    accounting={"weights":w.numel(),"fp32_before_bytes":linear.weight.numel()*linear.weight.element_size(),
                "qint8_unpacked_payload_bytes":w.int_repr().numel()*w.int_repr().element_size(),
                "scale_tensor_bytes":w.q_per_channel_scales().numel()*w.q_per_channel_scales().element_size(),
                "zero_point_tensor_bytes":w.q_per_channel_zero_points().numel()*w.q_per_channel_zero_points().element_size(),
                "in_features":q.in_features,"out_features":q.out_features}
    return q.eval(),accounting

def convert(model):
    import torch
    layers=runtime.text_layers(model)
    # Record identity for untouched named Parameters and non-FFN modules;
    # use storage addresses, not copies of the original floating weights.
    def untouched(name):return not any(f".mlp.{part}." in name for part in ("gate_proj","up_proj","down_proj"))
    before={n:(p.data_ptr(),tuple(p.shape),str(p.dtype)) for n,p in model.named_parameters() if untouched(n)}
    modules_before={n:id(m) for n,m in model.named_modules() if untouched(n+".") and n and ".mlp." not in n}
    def embedding_signature():
        if not hasattr(model,"get_input_embeddings") or not hasattr(model,"get_output_embeddings"):
            return None
        a=model.get_input_embeddings(); b=model.get_output_embeddings()
        if a is None or b is None:return None
        return (a.weight.data_ptr(),b.weight.data_ptr(),a.weight.data_ptr()==b.weight.data_ptr())
    tied_before=embedding_signature()
    updates=[]
    for i,(_,layer) in sorted(layers.items()):
        mlp=layer.mlp
        for name in ("gate_proj","up_proj","down_proj"):
            q,stats=quantize_linear(getattr(mlp,name))
            setattr(mlp,name,q)
            updates.append({"layer":i,"module":name,**stats})
    after={n:(p.data_ptr(),tuple(p.shape),str(p.dtype)) for n,p in model.named_parameters() if untouched(n)}
    modules_after={n:id(m) for n,m in model.named_modules() if untouched(n+".") and n and ".mlp." not in n}
    tied_after=embedding_signature()
    if before!=after or modules_before!=modules_after or tied_before!=tied_after:
        raise RuntimeError("Unexpected non-FFN parameter/module change")
    totals={k:int(sum(u[k] for u in updates)) for k in ("weights","fp32_before_bytes","qint8_unpacked_payload_bytes","scale_tensor_bytes","zero_point_tensor_bytes")}
    return {"layers":len(layers),"converted_projections":len(updates),"untouched_parameter_identity_verified":True,
            "untouched_module_identity_verified":True,
            "tied_embedding_before":tied_before[2] if tied_before else None,
            "tied_embedding_after":tied_after[2] if tied_after else None,
            "totals":totals,"projections":updates}

def _forward(model, ids, *, cache=None, total=None, use_cache=True):
    import torch
    mask=torch.ones((1,total or ids.shape[1]),dtype=ids.dtype)
    return model(input_ids=ids,attention_mask=mask,past_key_values=cache,use_cache=use_cache,
                 return_dict=True,logits_to_keep=1)

def _one(model,ids,continuation,*,fresh_check):
    import torch
    with runtime.fresh_text_state(model),torch.inference_mode():
        t=time.perf_counter_ns()
        a=_forward(model,ids)
        p=(time.perf_counter_ns()-t)/1e6
        if a.past_key_values is None:raise RuntimeError("Expected native KV/GDN cache")
        t=time.perf_counter_ns()
        b=_forward(model,continuation,cache=a.past_key_values,total=ids.shape[1]+1)
        d=(time.perf_counter_ns()-t)/1e6
        fresh=None
        if fresh_check:
            with runtime.fresh_text_state(model):
                fresh=_forward(model,torch.cat([ids,continuation],dim=1),use_cache=False).logits.float().cpu()
        return a.logits.float().cpu(),b.logits.float().cpu(),fresh,p,d

def _stats(samples):
    return {"samples":len(samples),"p50_ms":float(np.percentile(samples,50)),"p95_ms":float(np.percentile(samples,95))}

def discrepancy(a,b):
    import torch
    if a.shape!=b.shape or not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise RuntimeError("Invalid native logits")
    delta=a-b; ar=a.flatten();br=b.flatten()
    atop=set(a.topk(10,dim=-1).indices.flatten().tolist())
    btop=set(b.topk(10,dim=-1).indices.flatten().tolist())
    return {"mean_abs":float(delta.abs().mean()),"max_abs":float(delta.abs().max()),
            "relative_l2":float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(a).clamp_min(1e-12)),
            "cosine":float(torch.nn.functional.cosine_similarity(ar,br,dim=0)),
            "top1_equal":bool(a.argmax(-1).eq(b.argmax(-1)).all()),"top10_overlap":len(atop&btop)/10}

def summarize_checks(rows):
    return {"count":len(rows),"mean_relative_l2":float(np.mean([r["relative_l2"] for r in rows])),
            "p95_relative_l2":float(np.percentile([r["relative_l2"] for r in rows],95)),
            "max_max_abs":max(r["max_abs"] for r in rows),"top1_agreement":float(np.mean([r["top1_equal"] for r in rows])),
            "mean_top10_overlap":float(np.mean([r["top10_overlap"] for r in rows]))}

def run(model,ids,repeats,continuations=None):
    # Same fixed continuation for both variants, chosen from baseline argmax.
    import torch
    if continuations is None:
        with torch.inference_mode():
            continuations=[]
            for i in ids:
                with runtime.fresh_text_state(model):
                    continuations.append(_forward(model,i,use_cache=False).logits.argmax(-1).reshape(1,1))
    # Warm every prompt length. Numerical checks are separate from timed
    # calls so a fresh-prefix diagnostic cannot perturb an adjacent timed call.
    for tokens,next_token in zip(ids,continuations):
        _one(model,tokens,next_token,fresh_check=False)
    captures=[];cache_checks=[];prefill=[];decode=[]
    for i,(tokens,next_token) in enumerate(zip(ids,continuations)):
        a,b,f,_,_=_one(model,tokens,next_token,fresh_check=True)
        captures.append((a,b));cache_checks.append({"prompt":i,**discrepancy(f,b)})
    # Same fixed seeded shuffle for each model variant. Models are evaluated
    # in sequential blocks, since retaining both in RAM biases this host.
    rng=np.random.default_rng(20261229)
    for rep in range(repeats):
        for i in rng.permutation(len(ids)):
            _,_,_,p,d=_one(model,ids[i],continuations[i],fresh_check=False)
            prefill.append(p);decode.append(d)
    return captures,continuations,{"prefill":_stats(prefill),"cached_decode":_stats(decode),
                                   "cache_vs_fresh":summarize_checks(cache_checks),"cache_checks":cache_checks}

def _checkpoint_digests(path):
    p=Path(path)
    result={}
    for f in sorted([p/"config.json",*p.glob("*.safetensors")]):
        h=hashlib.sha256()
        with f.open("rb") as stream:
            while chunk:=stream.read(4*1024**2):h.update(chunk)
        result[f.name]={"sha256":h.hexdigest(),"bytes":f.stat().st_size}
    return result

def cache_diagnostic_gate(cache_summary,tolerance=5e-4):
    # Descriptive parity criterion borrowed from existing native runtime
    # tolerances; this benchmark did not tune a task-quality threshold.
    return {"passed":bool(cache_summary["max_max_abs"]<=tolerance and cache_summary["top1_agreement"]==1.0),
            "max_absolute_tolerance":tolerance,"requires_all_top1_equal":True,
            "scope":"Strict diagnostic max absolute tolerance and top1; not production task-quality certification."}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True);ap.add_argument("--revision");ap.add_argument("--report",type=Path,required=True)
    ap.add_argument("--threads",type=int,default=4);ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--backend",choices=["x86","fbgemm","onednn","qnnpack"],default="x86")
    args=ap.parse_args()
    if not 1<=args.repeats<=10 or not 1<=args.threads<=16:raise ValueError("Invalid repeat/thread count")
    import torch
    from transformers import AutoTokenizer
    if args.backend not in torch.backends.quantized.supported_engines:raise RuntimeError("Unavailable quantized engine")
    torch.backends.quantized.engine=args.backend
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2026)
    fingerprint=_checkpoint_digests(args.model)
    model,_=runtime.load_runtime(args.model,device="cpu",dtype="float32")
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    ids=[tok(x,add_special_tokens=False,return_tensors="pt").input_ids for x in PROMPTS]
    base_storage=_named_storage(model)
    baseline,continuations,base=run(model,ids,args.repeats)
    print("BASELINE",json.dumps({k:v for k,v in base.items() if k!="cache_checks"}),flush=True)
    surgery=convert(model);gc.collect()
    candidate_storage=_named_storage(model)
    if base_storage["named_parameter_numel"]-candidate_storage["named_parameter_numel"]!=surgery["totals"]["weights"]:
        raise RuntimeError("Unexpected changed floating parameter count")
    candidate,_,quant=run(model,ids,args.repeats,continuations)
    print("CANDIDATE",json.dumps({k:v for k,v in quant.items() if k!="cache_checks"}),flush=True)
    checks=[{"prompt":i,"stage":stage,**discrepancy(a,b)} for i,(src,dst) in enumerate(zip(baseline,candidate))
            for stage,a,b in zip(("prefill","cached_decode"),src,dst)]
    totals=surgery["totals"]; logical=sum(totals[k] for k in ("qint8_unpacked_payload_bytes","scale_tensor_bytes","zero_point_tensor_bytes"))
    report={"source":"Qwen/Qwen3.5-0.8B official local checkpoint","source_revision":args.revision,
            "threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads(),
            "torch":torch.__version__,"platform":platform.platform(),"quantized_engine":args.backend,
            "source_files":fingerprint,
            "scope":"Native CPU dynamic qint8 FFN only; native attention/GDN/cache/tied head retained.",
            "prompt_count":len(ids),"token_lengths":[int(i.shape[1]) for i in ids],"repeats":args.repeats,
            "timing_protocol":"Sequential baseline then INT8 blocks, same prompts/continuation/seeded order, warm all prompt lengths, correctness separately measured; no model load or fresh-prefix checks included.",
            "baseline":base,"candidate":quant,"numerical_comparison":summarize_checks(checks),"checks":checks,
            "cache_consistency_gate":{"baseline":cache_diagnostic_gate(base["cache_vs_fresh"]),
                                      "candidate":cache_diagnostic_gate(quant["cache_vs_fresh"]),
                                      "evaluation_note":"Post-hoc descriptive diagnostic on unchanged measurements; not a tuned threshold."},
            "surgery":surgery,"baseline_named_storage":base_storage,"candidate_named_storage":candidate_storage,
            "quantized_logical_weight_repr_bytes":logical,
            "logical_candidate_parameter_storage_bytes":candidate_storage["unique_parameter_storage_bytes"]+logical,
            "limitations":["Logical unpacked qint8+scale+zero-point tensor bytes, not backend packed memory, RSS or file size.",
                           "Dynamic activation quantization can alter cache-vs-fresh agreement due to batch/token-dependent ranges.",
                           "Final token logits + fixed continuation, no generated task quality or full-vocabulary sequence match.",
                           "Short warmed CPU model forward only; no ASR/TTS, no GPU, no model export.",
                           "Sequential blocks may reflect shared-host drift; not interleaved speed benchmark or target latency."]}
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("QUALITY",json.dumps(report["numerical_comparison"]),flush=True)

if __name__=="__main__":main()
