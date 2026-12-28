"""Budgeted C3072 physical FFN width search using dev final-logit sensitivity.

Each candidate modifies exactly one middle FFN of the original Qwen3.5,
uses train salience + separate ridge-dev regularization, measures full model
final-token distribution KL on a third allocation-dev set, restores the
original FFN bytes and verifies its digest. DP allocates widths with an exact
sum. Final comparisons use separately authored general reference completions
and the existing matched tool fixture; no heldout data drives the search.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from overthink import runtime
from experiments import compact_native_probe as compact
from experiments.heterogeneous_ffn_probe import allocate_widths, restore_switchback
from experiments.sequential_switchback_probe import (
    encoded_examples, sparse_teacher_targets, target_metrics,
)


WIDTHS=(2560,2816,3072,3328,3584)
ALLOCATION_DEV=[
    "Explain why a battery eventually runs out of charge.",
    "I changed my mind; leave the previous application as it was.",
    "What is 23 minus 6?",
    "Please suggest a concise title for a note about gardening.",
    "How can I tell the difference between a window and a tab?",
    "The command was just an example, not a request to execute anything.",
    "Объясни, почему летом земля нагревается сильнее.",
    "Я передумал: пока ничего не открывай, мы обсуждаем варианты.",
    "Сколько будет пятьдесят один минус четырнадцать?",
    "Придумай короткое название заметки о прогулке.",
    "В чём разница между выключением и перезагрузкой?",
    "Я только привёл пример команды, выполнять её не нужно.",
]
GENERAL_HOLDOUT=[
    ("Why do astronauts appear weightless in orbit?","They are in continuous free fall around Earth."),
    ("Calculate 8 times 17.","136."),
    ("What does the word voluntary mean?","It means done by choice, without being forced."),
    ("If I have two red balls and three blue balls, how many balls do I have?","Five."),
    ("Explain why a mirror reflects light.","Its smooth reflective surface sends light back in an orderly direction."),
    ("Write a short greeting to a colleague who returned from vacation.","Welcome back! I hope you had a wonderful vacation."),
    ("Почему звук нельзя услышать в вакууме?","Для распространения звука необходима материальная среда."),
    ("Сколько будет семь умножить на четырнадцать?","98."),
    ("Что означает слово добровольно?","По собственному желанию, без принуждения."),
    ("Если в коробке четыре карандаша и три ручки, сколько предметов?","Семь."),
    ("Чем отличается остров от полуострова?","Остров окружён водой со всех сторон, полуостров соединён с сушей."),
    ("Коротко поздравь коллегу с возвращением из отпуска.","С возвращением! Надеюсь, отпуск прошёл отлично."),
]


def last_token_logits(model,tokenizer,prompts,*,batch_size=4):
    """Independent text chat prompts, shared left-padding policy, last logit."""
    import torch
    device=next(model.parameters()).device
    encoded=[tokenizer.apply_chat_template([
        {"role":"system","content":"You are a helpful, concise assistant."},
        {"role":"user","content":p}],tokenize=False,add_generation_prompt=True,
        enable_thinking=False) for p in prompts]
    old_padding=tokenizer.padding_side
    tokenizer.padding_side="left"
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    rows=[]
    try:
        with runtime.fresh_text_state(model),torch.inference_mode():
            for i in range(0,len(encoded),batch_size):
                batch=tokenizer(encoded[i:i+batch_size],padding=True,add_special_tokens=False,
                                return_tensors="pt").to(device)
                if batch["input_ids"].shape[1]>256:raise ValueError("Allocation dev prompt too long")
                result=model(**batch,use_cache=False,return_dict=True,logits_to_keep=1)
                logits=result.logits.detach().float().cpu().clone()
                if logits.ndim!=3 or logits.shape[1]!=1:raise RuntimeError("Expected last-token logits")
                rows.append(logits[:,0,:])
        return torch.cat(rows,dim=0)
    finally:
        tokenizer.padding_side=old_padding


def distribution_kl(teacher,candidate):
    """Exact categorical KL over all vocabulary, averaged over prompt rows."""
    import torch
    if teacher.shape!=candidate.shape or teacher.ndim!=2 or not teacher.numel():
        raise ValueError("Logit shape mismatch")
    if not bool(torch.isfinite(teacher).all() and torch.isfinite(candidate).all()):
        raise ValueError("Nonfinite logits")
    a=torch.log_softmax(teacher.double(),dim=-1)
    b=torch.log_softmax(candidate.double(),dim=-1)
    kl=(a.exp()*(a-b)).sum(-1).clamp_min(0.)
    return {"mean_kl":float(kl.mean()),"max_kl":float(kl.max()),
            "top1_agreement":float((teacher.argmax(-1)==candidate.argmax(-1)).double().mean()),
            "rows":len(kl)}


def mlp_digest(mlp):
    digest=hashlib.sha256()
    for name in ("gate_proj","up_proj","down_proj"):
        array=getattr(mlp,name).weight.detach().cpu().contiguous().numpy()
        digest.update((name+"|"+str(array.dtype)+"|"+str(array.shape)+"\n").encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def build_candidate(layer,train,dev,width):
    if width==3584:return None,None
    down=layer.mlp.down_proj.weight.detach().float().cpu().numpy()
    idx,_,refit,calibration=compact.calibrate_layer(down,train,dev,width)
    layer.mlp=compact.make_native_switchback(layer.mlp,idx,refit)
    layer.mlp.mode="fast"
    return idx,calibration["choice"]


def restore_candidate(layer,idx,digest):
    if idx is not None:restore_switchback(layer,idx)
    if mlp_digest(layer.mlp)!=digest:
        raise RuntimeError("Original FFN parameter digest mismatch after restored candidate")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path);p.add_argument("--revision",default=None)
    p.add_argument("--report",required=True,type=Path);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--tool-ids",nargs="*",default=[])
    p.add_argument("--tool-max-new-tokens",type=int,default=48)
    p.add_argument("--blind-cases",type=Path,help="Optional independent predeclared fixture; evaluated on dense and both matched candidates")
    a=p.parse_args()
    if a.report.exists():raise FileExistsError("Refusing overwrite")
    if not 1<=a.threads<=8 or not 1<=a.repeats<=20 or not 1<=a.tool_max_new_tokens<=128:
        raise ValueError("Invalid bounds")
    import torch
    from threadpoolctl import threadpool_limits
    from transformers import AutoTokenizer
    torch.set_num_threads(a.threads);torch.manual_seed(20261229)
    report={"source":"Local official Qwen/Qwen3.5-0.8B checkpoint","revision":a.revision,
            "revision_basis":"Caller-supplied pin; local file digests identify actual loaded bytes",
            "source_files":compact.source_fingerprint(a.model),"dtype":"float32","device":"cpu","threads":a.threads,
            "width_choices":list(WIDTHS),"uniform_width":3072,"sum_width_target":22*3072,
            "allocation_dev_prompts":ALLOCATION_DEV,"general_holdout_examples":len(GENERAL_HOLDOUT),
            "objective":"Actual full-model final-token categorical KL on separate allocation-dev prompts, one FFN candidate at a time; exact matched budget DP over additive costs",
            "candidate_calibration":"Train-only channel salience, separate ridge development selection, then a third allocation-dev sensitivity set; no heldout fitting",
            "limitations":["Single-layer sensitivity costs are additive approximation; interactions can invalidate ranking.",
                "Short synthetic dev and heldout only; not general model quality.",
                "Uniform and heterogeneous packed prefixes evaluated in same native Switchback wrapper; final heterogeneous physical Compact parity checked.",
                "No GPU/quantized speed claim; no audio, external actions or model export.",
                "All candidate selection based on allocation-dev before heldout; matched old 18 fixture is exploratory."]}
    def save():a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    def tool_eval(stage,model,tok,blind=False):
        cases_path=a.blind_cases if blind else None
        if blind:
            from benchmarks.evaluate_relay import load_jsonl
            ids=[r["id"] for r in load_jsonl(cases_path)]
            key="blind_tool_subset"
        else:
            ids=a.tool_ids;key="matched_tool_subset"
        if not ids:return
        partial=[]
        report[stage][key+"_progress"]={"requested":len(ids),"completed":partial}
        def progress(row):
            partial.append(row);save()
            print("TOOL",stage,key,len(partial),len(ids),row["id"],row["decision"],flush=True)
        report[stage][key]=compact.tool_subset(model,tok,ids,a.tool_max_new_tokens,on_progress=progress,cases_path=cases_path)
        if blind:
            report[stage][key]["fixture_sha256"]=hashlib.sha256(cases_path.read_bytes()).hexdigest()
        del report[stage][key+"_progress"];save()
    with threadpool_limits(limits=a.threads,user_api="blas"):
        model,_=runtime.load_runtime(a.model,device="cpu",dtype="float32")
        tok=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
        native=runtime.text_layers(model)
        if len(native)!=24:raise RuntimeError("Expected 24 native layers")
        layers={i:native[i][1] for i in range(1,23)}
        if any(layer.mlp.gate_proj.weight.shape[0]!=3584 for layer in layers.values()):
            raise RuntimeError("Expected original 3584 FFNs")
        ids=[tok(s,add_special_tokens=False)["input_ids"] for s in compact.FIXED_EVAL_PROMPTS]
        before=runtime.probe_logits(model,ids)
        baseline_counts=compact.count_loaded(model)
        report["baseline"]={"counts":baseline_counts}
        teacher_general=sparse_teacher_targets(model,list(encoded_examples(tok,GENERAL_HOLDOUT,
            system="You are a helpful, concise assistant.")),32,2.)
        report["baseline"]["general_reference"]=target_metrics(model,teacher_general,2.)
        # General heldout above measured once; never used to select or tune.
        save()
        train=compact.capture_teacher(model,tok,layers,compact.TRAIN_PROMPTS)
        ridge_dev=compact.capture_teacher(model,tok,layers,compact.DEV_PROMPTS)
        teacher_alloc=last_token_logits(model,tok,ALLOCATION_DEV)
        # Independent one-prompt control measured with exactly the same batch
        # size/positions after *every* candidate restoration.
        restored_control=last_token_logits(model,tok,[ALLOCATION_DEV[0]],batch_size=1)
        report["restore_control_prompt"]=ALLOCATION_DEV[0]
        report["train_rows"]=len(train[1][0]);report["ridge_dev_rows"]=len(ridge_dev[1][0])
        digests={i:mlp_digest(layer.mlp) for i,layer in layers.items()}
        costs={};report["candidate_sensitivity"]={}
        for i,layer in layers.items():
            costs[i]={};layer_details={}
            for width in WIDTHS:
                idx,lam=build_candidate(layer,train[i],ridge_dev[i],width)
                if idx is None:
                    measures={"mean_kl":0.,"max_kl":0.,"top1_agreement":1.,"rows":len(ALLOCATION_DEV)}
                else:
                    measures=distribution_kl(teacher_alloc,last_token_logits(model,tok,ALLOCATION_DEV))
                restore_candidate(layer,idx,digests[i])
                restored=last_token_logits(model,tok,[ALLOCATION_DEV[0]],batch_size=1)
                restore_delta=float((restored-restored_control).abs().max())
                if not torch.equal(restored,restored_control):
                    raise RuntimeError(f"Restored dev control logits not exact at layer {i} width {width}: {restore_delta}")
                costs[i][width]=measures["mean_kl"]
                layer_details[str(width)]=measures|{"ridge_lambda":lam,"original_ffn_bytes_restored":True,
                    "restored_control_logits_exact":True,"restored_control_max_abs":restore_delta}
                print("SENSITIVITY",i,width,measures["mean_kl"],flush=True)
            report["candidate_sensitivity"][str(i)]=layer_details;save()
        report["all_candidates_restored_original"]=runtime.compare_logits(before,runtime.probe_logits(model,ids))
        if not report["all_candidates_restored_original"]["passed"]:
            raise RuntimeError("Original restored model parity mismatch")
        alloc=allocate_widths(list(costs.values()),22*3072,WIDTHS)
        widths=dict(zip(layers,alloc["widths"]))
        report["allocated_widths"]=widths
        report["uniform_additive_dev_kl"]=sum(c[3072] for c in costs.values())
        report["heterogeneous_additive_dev_kl"]=alloc["cost"]
        save()
        if a.blind_cases:tool_eval("baseline",model,tok,blind=True)
        # Evaluate uniform first, fully restore original, then predeclared dev
        # allocation; no score from either holdout can change widths.
        for stage,layout in [("uniform_C3072",{i:3072 for i in layers}),("heterogeneous_C3072",widths)]:
            masks={}
            for i,layer in layers.items():
                idx,_=build_candidate(layer,train[i],ridge_dev[i],layout[i]);masks[i]=idx
            active=baseline_counts["text_unique"]-3*1024*(22*3584-sum(layout.values()))
            report[stage]={"widths":layout,"nominal_active_text":active,
                "stored_counts":compact.count_loaded(model),
                "short_fixed":compact.eval_fixed(model,ids,before,a.repeats),
                "joint_allocation_dev_kl":distribution_kl(teacher_alloc,last_token_logits(model,tok,ALLOCATION_DEV)),
                "general_reference":target_metrics(model,teacher_general,2.)}
            save()
            if a.tool_ids:tool_eval(stage,model,tok)
            if a.blind_cases:tool_eval(stage,model,tok,blind=True)
            if stage=="uniform_C3072":
                for i,layer in layers.items():restore_candidate(layer,masks[i],digests[i])
                report["uniform_restored_original"]=runtime.compare_logits(before,runtime.probe_logits(model,ids))
                if not report["uniform_restored_original"]["passed"]:raise RuntimeError("Uniform restore parity failure")
                save()
            else:
                # All middle layers share original full weights until this final
                # physically narrowed control; no need to retain bulky candidate.
                packed=runtime.probe_logits(model,ids)
                for i,layer in layers.items():
                    if masks[i] is not None:layer.mlp=compact.collapse_native_switchback(layer.mlp)
                gc.collect()
                report[stage]["physical_counts"]=compact.count_loaded(model)
                report[stage]["packed_vs_physical"]=runtime.compare_logits(packed,runtime.probe_logits(model,ids))
                report[stage]["physical_count_verified"]=report[stage]["physical_counts"]["text_unique"]==active
                if not report[stage]["physical_count_verified"] or not report[stage]["packed_vs_physical"]["passed"]:
                    raise RuntimeError("Physical compact count or parity mismatch")
                save()
        del train,ridge_dev;gc.collect()
    print("REPORT",a.report,flush=True)

if __name__=="__main__":main()
