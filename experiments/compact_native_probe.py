"""Native Qwen3.5 physical dense FFN shrink; no model/activation export.

Capture each selected dense MLP's activated channels and output from separate
synthetic calibration and development prompts, learn an importance mask on
calibration only, physically narrow gate/up rows and down columns, evaluate
unchanged down weights vs dev-selected regularized down refits.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np

from overthink import runtime
from experiments.compact_ffn_probe import pick_channels, ridge_refit, metrics


TRAIN_PROMPTS = [
    "Tell me whether three and nine are prime numbers.",
    "I forgot my umbrella. What should I take outside?",
    "Explain how a desktop shortcut works without changing any files.",
    "Could you set a quiet reminder for a quarter of an hour?",
    "Do not execute the next phrase; explain what opening a document means.",
    "I wanted to pause the song, not close the player.",
    "Write a single friendly greeting to someone arriving home.",
    "What are the colors on a standard traffic light?",
    "Расскажи, зачем нужен диспетчер задач в Windows.",
    "Поставь таймер на семь минут, если это возможно.",
    "Не закрывай текущее окно, просто объясни его назначение.",
    "Сколько будет сорок два разделить на семь?",
    "Скажи коротко, зачем растениям солнечный свет.",
    "Останови старую задачу и дождись следующей команды.",
    "Я передумал: открой папку вместо браузера.",
    "Что означает сохранение файла и чем оно отличается от экспорта?",
]
DEV_PROMPTS = [
    "Is it possible to rename a file without moving it?",
    "Please tell me the difference between mute and pause.",
    "Could you remind me to look at my homework in two hours?",
    "Talk to me about the weather, no search needed.",
    "Вместо изменения настроек объясни, что такое яркость.",
    "Покажи, как посчитать восемь умножить на девять без открытия приложений.",
    "Только скажи, какой сегодня месяц; ничего не меняй.",
    "Перестань выполнять команду. Я задам другой вопрос.",
]
FIXED_EVAL_PROMPTS = ["Hi Lumi. What time is it?", "Люми, открой калькулятор."]
LAMBDAS = (.1, 1.)


def source_fingerprint(model_dir):
    """Hash local checkpoint inputs; caller revision is a label, not remote proof."""
    path=Path(model_dir)
    filenames={"config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
               "special_tokens_map.json","added_tokens.json","vocab.json","merges.txt",
               "tokenizer.model","chat_template.jinja","model.safetensors.index.json",
               "preprocessor_config.json","video_preprocessor_config.json","processor_config.json"}
    items=sorted(p for p in path.iterdir() if p.is_file() and
                 (p.name in filenames or p.suffix==".safetensors"))
    if not any(p.suffix==".safetensors" for p in items):
        raise ValueError("Expected local safetensors source")
    out=[]
    for file in items:
        h=hashlib.sha256()
        with file.open("rb") as fp:
            for chunk in iter(lambda:fp.read(8*1024*1024),b""):
                h.update(chunk)
        out.append({"name":file.name,"bytes":file.stat().st_size,"sha256":h.hexdigest()})
    return out


def capture_teacher(model, tokenizer, layers, prompts, *, batch_size=4):
    """Observe actual down_proj input (=SwiGLU activation) and teacher output."""
    import torch
    device=next(model.parameters()).device
    collected={i:{"a":[],"y":[]} for i in layers}
    current_mask=None
    def hook_for(i):
        def hook(module,args,output):
            a=args[0]; y=output
            if a.ndim != 3 or y.ndim != 3 or current_mask is None or tuple(a.shape[:2])!=tuple(current_mask.shape):
                raise RuntimeError("Expected native rank-3 MLP down input/output and padding mask")
            # Boolean indexing creates a bounded copy of non-padding positions.
            collected[i]["a"].append(a[current_mask].detach().float().cpu().numpy().copy())
            collected[i]["y"].append(y[current_mask].detach().float().cpu().numpy().copy())
        return hook
    handles=[module.mlp.down_proj.register_forward_hook(hook_for(i)) for i,module in layers.items()]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    try:
        with runtime.fresh_text_state(model),torch.inference_mode():
            for start in range(0,len(prompts),batch_size):
                batch=tokenizer(prompts[start:start+batch_size],padding=True,
                                add_special_tokens=False,return_tensors="pt").to(device)
                current_mask=batch["attention_mask"].bool()
                # Full native text path, only one logit row to bound memory.
                output=model(**batch,use_cache=False,return_dict=True,logits_to_keep=1)
                del output
    finally:
        for handle in handles:
            handle.remove()
    result={}
    for i,parts in collected.items():
        if not parts["a"] or not parts["y"]:
            raise RuntimeError(f"No capture in layer {i}")
        result[i] = (np.concatenate(parts["a"]),np.concatenate(parts["y"]))
    if len({len(a) for a,_ in result.values()})!=1:
        raise RuntimeError("Layer captures must cover same token rows")
    return result


def _denom(y, floor):
    return np.maximum(np.linalg.norm(y.astype(np.float64),axis=1),floor)


def calibrate_layer(down, train_capture, dev_capture, keep):
    """Learn salience on train rows, select refit lambda only on dev."""
    at,yt=train_capture; av,yv=dev_capture
    floor=max(float(np.median(np.linalg.norm(yt.astype(np.float64),axis=1)))*1e-6,1e-12)
    dt,dv=_denom(yt,floor),_denom(yv,floor)
    idx=pick_channels(at,down,keep,dt)
    base=np.ascontiguousarray(down[:,idx])
    candidates=[(None,base)]
    for reg in LAMBDAS:
        candidates.append((reg,ridge_refit(at[:,idx],yt,base,dt,reg)))
    scores=[]
    for reg,weights in candidates:
        scores.append({"lambda":reg,
            "train":metrics(yt,at[:,idx]@weights.T,dt),
            "development":metrics(yv,av[:,idx]@weights.T,dv)})
    choice=min(range(len(scores)),key=lambda j:scores[j]["development"]["mean"])
    # Return copies of both packed down projections, not the whole teacher.
    return idx,base,np.ascontiguousarray(candidates[choice][1]),{
        "choice":scores[choice]["lambda"],"development_candidates":scores,
        "kept_width":int(keep),"source_width":int(down.shape[1])}


def narrow_ffn(mlp, indices, down):
    """Replace three native bias-free Linear modules, not merely mask channels."""
    import torch
    nn=torch.nn
    for key in ("gate_proj","up_proj","down_proj"):
        module=getattr(mlp,key,None)
        if not isinstance(module,nn.Linear) or module.bias is not None:
            raise ValueError("Expected native bias-free SwiGLU")
    old=mlp.gate_proj.weight
    hidden=old.shape[1]; width=len(indices)
    if len(set(int(i) for i in indices)) != width or min(indices)<0 or max(indices)>=old.shape[0]:
        raise ValueError("Invalid compact FFN channel mask")
    if tuple(down.shape)!=(hidden,width):
        raise ValueError("Incorrect narrow down projection shape")
    idx=torch.as_tensor(indices,dtype=torch.long,device=old.device)
    def packed_linear(weight):
        weight=weight.detach().contiguous()
        layer=nn.Linear(weight.shape[1],weight.shape[0],bias=False,device="meta",dtype=weight.dtype)
        layer.weight=nn.Parameter(weight,requires_grad=False)
        return layer.eval()
    with torch.no_grad():
        gate=mlp.gate_proj.weight.index_select(0,idx)
        up=mlp.up_proj.weight.index_select(0,idx)
        down_t=torch.as_tensor(down,dtype=old.dtype,device=old.device).clone()
        mlp.gate_proj=packed_linear(gate)
        mlp.up_proj=packed_linear(up)
        mlp.down_proj=packed_linear(down_t)
        if hasattr(mlp,"intermediate_size"):
            mlp.intermediate_size=width
    return mlp


def make_native_switchback(mlp, selected, down_fast):
    """Retain all original FFN weights; make selected rows a contiguous prefix."""
    import torch
    nn=torch.nn
    width=mlp.gate_proj.weight.shape[0]
    selected=np.asarray(selected,dtype=np.int64)
    if selected.ndim!=1 or not 0<len(selected)<width or len(set(selected))!=len(selected):
        raise ValueError("Invalid switchback retained channels")
    if min(selected)<0 or max(selected)>=width:
        raise ValueError("Switchback channel outside FFN")
    permutation=np.concatenate([selected,np.setdiff1d(np.arange(width),selected)])
    original=mlp.down_proj.weight.detach().float().cpu().numpy()
    reordered=np.ascontiguousarray(original[:,permutation])
    # Reuse native class and its activation. Full mathematical function remains.
    narrow_ffn(mlp,permutation,reordered)

    class Switchback(nn.Module):
        def __init__(self):
            super().__init__()
            self.native=mlp
            hidden=mlp.gate_proj.weight.shape[1]
            self.fast_width=len(selected)
            if tuple(down_fast.shape)!=(hidden,self.fast_width):
                raise ValueError("Switchback down_fast shape mismatch")
            self.down_fast=nn.Linear(self.fast_width,hidden,bias=False,device="meta",
                                    dtype=mlp.gate_proj.weight.dtype)
            weight=torch.as_tensor(down_fast,dtype=mlp.gate_proj.weight.dtype,
                                   device=mlp.gate_proj.weight.device).clone().contiguous()
            self.down_fast.weight=nn.Parameter(weight,requires_grad=False)
            self.mode="full"
        def forward(self,x):
            if self.mode=="full":
                return self.native(x)
            if self.mode!="fast":
                raise ValueError("Unknown switchback mode")
            g=self.native.gate_proj.weight[:self.fast_width]
            u=self.native.up_proj.weight[:self.fast_width]
            z=self.native.act_fn(torch.nn.functional.linear(x,g))*torch.nn.functional.linear(x,u)
            return self.down_fast(z)
    return Switchback().eval()


def collapse_native_switchback(switchback):
    """Physically drop inactive suffix for the Compact control once probe ends."""
    return narrow_ffn(switchback.native,np.arange(switchback.fast_width),
                      switchback.down_fast.weight.detach().float().cpu().numpy())


def replace_down(mlp, weights):
    import torch
    with torch.no_grad():
        p=mlp.down_proj.weight
        if tuple(p.shape)!=tuple(weights.shape):
            raise ValueError("Compact refit shape mismatch")
        p.copy_(torch.as_tensor(weights,dtype=p.dtype,device=p.device))


def count_loaded(model):
    # named_parameters removes duplicate Parameter objects, including tied head.
    named=list(model.named_parameters())
    total=sum(p.numel() for _,p in named)
    vision=sum(p.numel() for n,p in named if n.startswith("model.visual.") or n.startswith("visual."))
    mtp=sum(p.numel() for n,p in named if n.startswith("mtp.") or ".mtp." in n)
    return {"loaded_unique":int(total),"vision":int(vision),"mtp":int(mtp),
            "text_unique":int(total-vision-mtp),
            "text_count_basis":"Unique parameters excluding named model.visual/visual and MTP modules; tied head deduplicated."}


def qwen_cache_inventory(model,token_ids):
    """Measured native Qwen hybrid cache shape/bytes, fresh prefill + one step."""
    import torch
    device=next(model.parameters()).device
    ids=torch.as_tensor([token_ids],device=device,dtype=torch.long)
    def inventory(cache):
        rows=[];totals={};seen=set();allocated=0
        for attr in ("key_cache","value_cache","conv_states","recurrent_states"):
            tensors=getattr(cache,attr,None)
            if tensors is None:raise RuntimeError(f"Unsupported native cache: missing {attr}")
            logical=0
            for i,t in enumerate(tensors):
                if t is None:continue
                nbytes=t.numel()*t.element_size();logical+=nbytes
                storage=t.untyped_storage();key=(str(t.device),storage.data_ptr())
                unique_storage=0
                if key not in seen:
                    seen.add(key);unique_storage=storage.nbytes();allocated+=unique_storage
                rows.append({"layer":i,"kind":attr,"shape":list(t.shape),"dtype":str(t.dtype),
                             "logical_bytes":nbytes,"unique_storage_bytes":unique_storage})
            totals[attr]=logical
        return {"logical_bytes_by_kind":totals,"logical_bytes":sum(totals.values()),
                "unique_underlying_storage_bytes":allocated,"tensors":rows}
    with runtime.fresh_text_state(model),torch.inference_mode():
        first=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=True,
                    return_dict=True,logits_to_keep=1)
        cache=first.past_key_values
        before=inventory(cache)
        second=model(input_ids=ids[:,-1:],attention_mask=torch.ones((1,ids.shape[1]+1),device=device,dtype=torch.long),
                     past_key_values=cache,use_cache=True,return_dict=True,logits_to_keep=1)
        after=inventory(second.past_key_values)
    return {"prompt_tokens":len(token_ids),"cached_step_tokens":1,"prefill":before,"after_cached_step":after,
            "logical_byte_growth":after["logical_bytes"]-before["logical_bytes"],
            "basis":"Actual tensor nbytes and deduplicated backing storage only; excludes weights, allocator overhead, temporary activations"}


def timing(model,ids,repeats=3):
    """Same operation as experiments.phaseweave_native_probe."""
    runtime.probe_logits(model,[ids]) # one untimed warmup
    samples=[]
    for _ in range(repeats):
        start=time.perf_counter()
        runtime.probe_logits(model,[ids])
        samples.append((time.perf_counter()-start)*1000.)
    return {"operation":"one short prefill plus one cached decode (including CPU logits copy)",
            "samples_ms":samples,"p50_ms":statistics.median(samples),
            "p95_ms":float(np.percentile(samples,95)), "warmup":1,
            "samples":repeats}


def timing_switchback(model,layers,ids,repeats):
    """Alternating paired warmed fresh-cache probes; no mode transition in a cache."""
    samples={"full":[],"fast":[]}
    def run(mode,measure):
        for layer in layers.values():
            layer.mlp.mode=mode
        start=time.perf_counter()
        runtime.probe_logits(model,[ids])
        if measure:
            samples[mode].append((time.perf_counter()-start)*1000.)
    run("full",False);run("fast",False)
    for i in range(repeats):
        for mode in (("full","fast") if i%2==0 else ("fast","full")):
            run(mode,True)
    for layer in layers.values():
        layer.mlp.mode="fast"
    return {mode:{"samples_ms":v,"p50_ms":statistics.median(v),
            "p95_ms":float(np.percentile(v,95)),"samples":len(v),"warmup":1}
            for mode,v in samples.items()}


def eval_fixed(model,ids,before,repeats):
    after=runtime.probe_logits(model,ids)
    value=runtime.compare_logits(before,after)
    value["noninferior_not_expected"]=True
    value["purpose"]="Destructive pruning logit drift (not a parity-preserving conversion)"
    value["timing"]=timing(model,ids[0],repeats)
    return value


def tool_subset(model,tokenizer,ids,max_tokens,on_progress=None,cases_path=None):
    if not ids:
        return None
    # Reuse existing harness. No actions executed; report aggregate scores only.
    from benchmarks.run_relay_baseline import run_cases
    from benchmarks.evaluate_relay import load_jsonl,evaluate
    here=Path(__file__).resolve().parents[1]/"benchmarks"
    cases=load_jsonl(Path(cases_path) if cases_path else here/"relay_live_cases.jsonl")
    by_id={r["id"]:r for r in cases}
    if any(x not in by_id for x in ids):
        raise ValueError("Unknown tool fixture ids")
    chosen=[by_id[x] for x in ids]
    spec=json.loads((here/"relay_tools.json").read_text())
    def cleaned(r):
        # The fixture is synthetic; no user-provided text or arbitrary raw
        # generation is persisted, only typed predictions and timings.
        return {"id":r["id"],"decision":r.get("decision"),
                "tool":r.get("tool"),"arguments":r.get("arguments"),
                "input_tokens":r["input_tokens"],"output_tokens":r["output_tokens"],
                "latency_ms":r["latency_ms"]}
    rows=run_cases(model,tokenizer,chosen,spec,max_new_tokens=max_tokens,device="cpu",
                   callback=(lambda r:on_progress(cleaned(r))) if on_progress else None)
    report=evaluate(chosen,rows,spec)
    case_metrics={r["id"]:{"schema_valid":r["schema_valid"],"decision_correct":r["decision_correct"],
        "exact":r["exact"],"args_correct":r["args_correct"]} for r in report["per_case"]}
    return {"case_ids":ids,"max_new_tokens":max_tokens,"metrics":report["metrics"],
            "latency":report["latency"],"outputs":[cleaned(r)|case_metrics[r["id"]] for r in rows]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--revision",default=None)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--width",type=int,default=2688)
    p.add_argument("--verify-switchback",action="store_true",help="Test actual full-model dual-width mode before collapsing to Compact")
    p.add_argument("--tool-ids",nargs="*",default=[])
    p.add_argument("--tool-max-new-tokens",type=int,default=40)
    args=p.parse_args()
    if args.verify_switchback and not 1<=args.width<3584:
        raise ValueError("Switchback requires 1 <= width < 3584")
    if args.report.exists():
        raise FileExistsError("Refusing to overwrite report")
    if not 1<=args.threads<=8 or not 1<=args.repeats<=20 or not 1<=args.tool_max_new_tokens<=128:
        raise ValueError("Invalid bounded probe options")
    import torch
    from transformers import AutoTokenizer
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261229)

    result={"source":"Local official Qwen/Qwen3.5-0.8B checkpoint",
            "revision":args.revision,"revision_basis":"Caller-supplied pin; local file digests identify bytes actually loaded",
            "source_files":source_fingerprint(args.model),"dtype":"float32","device":"cpu",
            "torch":torch.__version__,"platform":platform.platform(),"threads":args.threads,
            "architecture":"22 physically narrowed middle MLPs; first and last dense; attention/GDN/cache, tied LM head and tokenizer unchanged",
            "layers":list(range(1,23)),"new_width":args.width,
            "calibration":{"train_prompts":len(TRAIN_PROMPTS),"development_prompts":len(DEV_PROMPTS),
                "train_development_disjoint_by_prompt":True,
                "method":"Train-only relative activation salience weighted by down-column norm; optional ridge chosen using separate dev prompt rows."},
            "eval_prompts":FIXED_EVAL_PROMPTS,
            "limitations":["No end-to-end distillation, training or quantized/GPU runtime",
                "Single small synthetic calibration/development set, no downstream quality claim",
                "Logit drift tests compare to base, not model quality",
                "No ASR/TTS or real-world voice latency; tool fixture predicts only",
                "No captured activations or large weight exports"]}
    def save():
        args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    with threadpool_limits(limits=args.threads,user_api="blas"):
        model,_=runtime.load_runtime(args.model,device="cpu",dtype="float32")
        tok=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True,trust_remote_code=False)
        native=runtime.text_layers(model)
        if len(native)!=24:
            raise RuntimeError("Expected official 24-layer Qwen3.5")
        layers={i:native[i][1] for i in range(1,23)}
        if any(module.mlp.gate_proj.weight.shape[0] != 3584 for module in layers.values()):
            raise RuntimeError("Expected original 3584 FFN, not modified checkpoint")
        if not 1<=args.width<=3584:
            raise ValueError("Width outside original intermediate size")
        ids=[tok(p,add_special_tokens=False)["input_ids"] for p in FIXED_EVAL_PROMPTS]
        before=runtime.probe_logits(model,ids)
        base_counts=count_loaded(model)
        result["baseline"]={**base_counts,"timing":timing(model,ids[0],args.repeats)}
        save()
        print("BASELINE",json.dumps(result["baseline"]),flush=True)
        train=capture_teacher(model,tok,layers,TRAIN_PROMPTS)
        dev=capture_teacher(model,tok,layers,DEV_PROMPTS)
        result["calibration"]["train_rows"]=len(train[1][0]);result["calibration"]["development_rows"]=len(dev[1][0])
        if result["calibration"]["train_rows"]<80 or result["calibration"]["development_rows"]<30:
            raise RuntimeError("Insufficient teacher capture rows")
        refits={}
        result["per_layer"]={}
        for i,layer in layers.items():
            dense=layer.mlp.down_proj.weight.detach().float().cpu().numpy()
            chosen,base,refit,report=calibrate_layer(dense,train.pop(i),dev.pop(i),args.width)
            if args.verify_switchback:
                layer.mlp=make_native_switchback(layer.mlp,chosen,base)
            else:
                narrow_ffn(layer.mlp,chosen,base)
            refits[i]=refit
            result["per_layer"][str(i)]=report
            print("LAYER",i,"choice",report["choice"],"dev",min(v["development"]["mean"] for v in report["development_candidates"]),flush=True)
        del train,dev
        gc.collect()
        if args.verify_switchback:
            sb_counts=count_loaded(model)
            extra_expected=22*1024*args.width
            if sb_counts["loaded_unique"]-base_counts["loaded_unique"] != extra_expected:
                raise RuntimeError("Switchback stored parameter count mismatch")
            # Fresh probes in each mode; never reuse cache produced by other mode.
            full_check=eval_fixed(model,ids,before,args.repeats)
            full_check["purpose"]="Mathematically exact full path after consistent channel reordering, numerical tolerance"
            full_check["noninferior_not_expected"]=False
            for layer in layers.values():
                layer.mlp.mode="fast"
            fast_check=eval_fixed(model,ids,before,args.repeats)
            fast_logits=runtime.probe_logits(model,ids)
            result["switchback"]={"stored_counts":sb_counts,"added_down_fast":extra_expected,
                "nominal_full_active_text":base_counts["text_unique"],
                "nominal_fast_active_text":base_counts["text_unique"]-22*3*1024*(3584-args.width),
                "full_vs_baseline":full_check,"fast_no_refit_vs_baseline":fast_check,
                "interleaved_warm_timing":timing_switchback(model,layers,ids[0],args.repeats),
                "cache_policy":"Fresh prefill per mode; switching prior Fast-conditioned cache would not recover pristine Full state."}
            save()
            print("SWITCHBACK",json.dumps(result["switchback"]),flush=True)
            for layer in layers.values():
                sb=layer.mlp
                layer.mlp=collapse_native_switchback(sb)
            del sb
            gc.collect()
            result["switchback"]["fast_vs_physical_compact"]=runtime.compare_logits(fast_logits,runtime.probe_logits(model,ids))
            del fast_logits
            save()
        narrowed=count_loaded(model)
        expected_reduction=22*3*1024*(3584-args.width)
        result["narrow_counts"]=narrowed|{"expected_reduction":expected_reduction,
            "actual_reduction":base_counts["loaded_unique"]-narrowed["loaded_unique"],
            "exact_count_matches":base_counts["loaded_unique"]-narrowed["loaded_unique"]==expected_reduction,
            "source_text_formula_count":752393024,
            "narrow_text_formula_count":752393024-expected_reduction}
        if not result["narrow_counts"]["exact_count_matches"]:
            raise RuntimeError("Physical parameter reduction did not match plan")
        result["no_refit"]=eval_fixed(model,ids,before,args.repeats)
        save()
        print("NO_REFIT",json.dumps({"counts":narrowed,"checks":result["no_refit"]}),flush=True)
        for i,weights in refits.items():
            replace_down(layers[i].mlp,weights)
        refits.clear(); gc.collect()
        result["dev_selected_ridge"]=eval_fixed(model,ids,before,args.repeats)
        save()
        print("REFIT",json.dumps(result["dev_selected_ridge"]),flush=True)
        if args.tool_ids:
            result["dev_selected_ridge"]["tool_subset"]=tool_subset(model,tok,args.tool_ids,args.tool_max_new_tokens)
            save()
            print("TOOL",json.dumps(result["dev_selected_ridge"]["tool_subset"]),flush=True)
    print("REPORT",args.report,flush=True)


if __name__=="__main__":
    main()
